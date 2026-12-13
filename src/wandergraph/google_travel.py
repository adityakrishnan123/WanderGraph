"""Real flights and hotels from Google Flights and Google Hotels, through SerpApi.

It also finds trains, buses, sights and restaurants on Google Maps, and searches the web.

SerpApi's free plan allows 250 searches a month, so results are kept on disk for a while and
each trip has a limit. If a search fails, this says so. It never fills in made-up options.
"""

import json
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from pathlib import Path

import httpx
from pydantic import BaseModel, SecretStr, TypeAdapter

from wandergraph.live_data import DataUnavailableError, get_json
from wandergraph.places import (
    NOTABLE_AIRPORT_KM,
    City,
    airport_distance_km,
    airports_near,
    country_name,
    distance_km,
    distance_to,
)
from wandergraph.prices import WebResult
from wandergraph.tracing import Trace
from wandergraph.travel_options import (
    MORNING,
    FlightOption,
    HotelOption,
    Place,
    ground_transfer,
)

SEARCH_URL = "https://serpapi.com/search.json"
CACHE_HOURS = 12
WEB_CACHE_HOURS = 30 * 24  # ticket prices and opening hours change slowly
MAX_SEARCHES_PER_TRIP = 25
MAX_PLACES = 15
HOTELS_PER_TIER = 5
MAX_WEB_RESULTS = 6
GROUND_ONLY_KM = 150  # closer than this, people go by road or rail
GROUND_KM = 500  # up to here, trains and buses are worth comparing with flights
MIN_RATING = 3.5
MAX_HOTEL_KM = 60  # further than this, Google found another place with the same name
DAYS_ON_SALE = 330  # airlines sell seats about 11 months ahead


class SerpApiProvider:
    is_live = True
    notes = (
        f"Flights and hotels are real results from Google, checked in the last {CACHE_HOURS} "
        "hours. Prices change, so confirm them before you book.",
        "Fares are separate one-way tickets. A return ticket may be cheaper.",
        "Train and bus times come from timetables on Google Maps. Check that the service runs on "
        "your date. Their fares are typical for the route, not for one departure or class.",
        "Hotel prices are for a room for two, and taxes may be extra.",
    )

    def __init__(
        self,
        api_key: SecretStr,
        client: httpx.Client,
        cache: Path | None = None,
        trace: Trace | None = None,
        before_search: Callable[[], None] = lambda: None,
    ):
        self._trace = trace or Trace()
        self._key = api_key
        self._client = client
        self._cache = cache or Path.home() / ".wandergraph" / "cache"
        self._searches = 0
        self._before_search = before_search  # may refuse by raising DataUnavailableError

    def flights(
        self,
        origin: City,
        destination: City,
        day: date,
        travelers: int,
        after: clock = MORNING,
    ) -> list[FlightOption]:
        """Flights, trains and buses on one day. "after" is the earliest start by train or bus."""
        km = distance_km(origin, destination)
        ground = self._transit(origin, destination, day, after) if km <= GROUND_KM else []
        flights = [] if km <= GROUND_ONLY_KM else self._flights(origin, destination, day, travelers)
        if not ground and not flights and km <= GROUND_KM:
            ride = ground_transfer(origin, destination, day, "By road (no timetable found)")
            return [ride.model_copy(update={"price_usd": Decimal(0), "price_known": False})]
        return flights + ground

    def _flights(
        self, origin: City, destination: City, day: date, travelers: int
    ) -> list[FlightOption]:
        leave, arrive = airports_near(origin), airports_near(destination)
        if not leave or not arrive:
            return []
        params = {
            "engine": "google_flights",
            "departure_id": ",".join(leave),
            "arrival_id": ",".join(arrive),
            "outbound_date": day.isoformat(),
            "type": 2,  # one way
            "adults": travelers,
        }
        return self.cached(
            FlightOption, params, lambda data: _read_flights(data, origin, destination, travelers)
        )

    def _transit(
        self, origin: City, destination: City, day: date, after: clock
    ) -> list[FlightOption]:
        # Google takes the time as if the local clock were UTC.
        moment = int(datetime.combine(day, after, UTC).timestamp())
        params = {
            "engine": "google_maps_directions",
            # Names, as map coordinates often find nothing.
            "start_addr": f"{origin.name}, {country_name(origin.country_code)}",
            "end_addr": f"{destination.name}, {country_name(destination.country_code)}",
            "travel_mode": 3,
            "time": f"depart_at:{moment}",
        }
        try:
            return self.cached(
                FlightOption,
                params,
                lambda data: _read_transit(data, origin, destination, day, after),
            )
        except DataUnavailableError:
            return []  # flights may still be found

    def places(self, kind: str, city: City) -> list[Place]:
        """Real places from Google Maps, such as kind="vegetarian restaurants"."""
        params = {
            "engine": "google_maps",
            "type": "search",
            "q": f"{kind} in {city.name}, {country_name(city.country_code)}",
            "ll": f"@{city.latitude},{city.longitude},13z",
        }
        for last_try in (False, True):  # this search fails now and then
            try:
                return self.cached(Place, params, _read_places, WEB_CACHE_HOURS)
            except DataUnavailableError:
                if last_try:
                    raise
        return []

    def search_web(self, query: str) -> list[WebResult]:
        params = {"engine": "google", "q": query}
        return self.cached(WebResult, params, _read_web, WEB_CACHE_HOURS)

    def hotels(
        self, city: City, check_in: date, check_out: date, travelers: int
    ) -> list[HotelOption]:
        params = {
            "engine": "google_hotels",
            "q": f"hotels in {city.name}, {country_name(city.country_code)}",
            "check_in_date": check_in.isoformat(),
            "check_out_date": check_out.isoformat(),
            "adults": min(travelers, 2),
        }
        return self.cached(
            HotelOption, params, lambda data: _read_hotels(data, city, check_in, check_out)
        )

    def cached[T: BaseModel](
        self,
        model: type[T],
        params: dict,
        read: Callable[[dict], list[T]],
        hours: int = CACHE_HOURS,
    ) -> list[T]:
        """Use a saved result if it is recent enough, or search and save what "read" finds."""
        name = sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:32]
        file = self._cache / f"{name}.json"
        options = TypeAdapter(list[model])
        try:
            if time.time() - file.stat().st_mtime < hours * 3600:
                saved = json.loads(file.read_bytes())
                if all(model.model_fields.keys() <= each.keys() for each in saved):
                    self._trace.add("search", engine=params["engine"], saved=True, error="")
                    return options.validate_python(saved)
                # Saved by an older version that knew less, such as no photos. Search again.
        except (OSError, ValueError, AttributeError):
            pass  # not saved yet, or not readable, so search again

        found = read(self._search(params))
        if found:
            try:
                self._cache.mkdir(parents=True, exist_ok=True)
                file.write_bytes(options.dump_json(found))
            except OSError:
                pass  # saving is only a convenience
        return found

    def _search(self, params: dict) -> dict:
        if self._searches >= MAX_SEARCHES_PER_TRIP:
            raise DataUnavailableError("This trip has used all its searches.")
        self._before_search()
        self._searches += 1
        problem = "failed"
        try:
            data = self._request(params)
            problem = ""
            return data
        finally:
            self._trace.add("search", engine=params["engine"], saved=False, error=problem)

    def _request(self, params: dict) -> dict:
        options = {"currency": "USD", "hl": "en", "api_key": self._key.get_secret_value()}
        try:
            data = get_json(self._client, SEARCH_URL, params | options, timeout=60)
        except DataUnavailableError as error:
            raise DataUnavailableError(
                "The travel search failed. Check the SerpApi key, and whether the "
                "free monthly searches are used up."
            ) from error
        problem = str(data.get("error", ""))
        if problem and "any results" not in problem:
            raise DataUnavailableError("The travel search returned an error.")
        return data


def last_day_on_sale(today: date) -> date:
    return today + timedelta(days=DAYS_ON_SALE)


def start_date_problem(start: date, duration_days: int, today: date) -> str:
    """Why real prices can't be searched for this date, or "" if they can."""
    if start <= today:
        return "Real flights can only be searched from tomorrow on."
    if start + timedelta(days=duration_days - 1) > last_day_on_sale(today):
        return f"Flights are only on sale until about {last_day_on_sale(today)}."
    return ""


def _read_flights(
    data: dict, origin: City, destination: City, travelers: int
) -> list[FlightOption]:
    link = data.get("search_metadata", {}).get("google_flights_url", "")
    flights = []
    for item in [*data.get("best_flights", []), *data.get("other_flights", [])]:
        try:
            legs = item["flights"]
            first, last = legs[0]["departure_airport"], legs[-1]["arrival_airport"]
            airlines = " + ".join(dict.fromkeys(leg["airline"] for leg in legs))
            numbers = ", ".join(leg["flight_number"] for leg in legs)
            flights.append(
                FlightOption(
                    name=f"{airlines} {numbers}",
                    mode="flight",
                    origin=origin,
                    destination=destination,
                    from_airport=first["id"],
                    to_airport=last["id"],
                    departs=datetime.fromisoformat(first["time"]),
                    arrives=datetime.fromisoformat(last["time"]),
                    stops=len(legs) - 1,
                    hours=round(item["total_duration"] / 60, 1),
                    price_usd=_per_person(item["price"], travelers),
                    is_live=True,
                    link=link,
                    note=_airport_note(first["id"], origin)
                    or _airport_note(last["id"], destination),
                )
            )
        except (KeyError, IndexError, TypeError, ValueError):
            continue  # some results have no price
    return _choose_flights(flights)


def _read_transit(
    data: dict, origin: City, destination: City, day: date, after: clock
) -> list[FlightOption]:
    link = data.get("search_metadata", {}).get("google_maps_directions_url", "")
    options: dict[str, FlightOption] = {}
    for item in data.get("directions", []):
        try:
            rides = [trip for trip in item["trips"] if trip["travel_mode"] == "Transit"]
            starts = datetime.strptime(item["start_time"].replace("\u202f", " "), "%I:%M %p").time()
            if not rides or starts < after:
                continue  # an earlier time means the service runs the next day
            departs = datetime.combine(day, starts)
            # The rest are local buses and metros to and from the station.
            main = max(rides, key=lambda ride: ride["duration"])
            stop = main["start_stop"]
            operator = main["service_run_by"]
            boards = stop["time"].replace("\u202f", " ")
            name = f"{operator['name']}, {main['title']}, from {stop['name']} at {boards}"
            if name not in options or item["duration"] / 3600 < options[name].hours - 0.1:
                options[name] = FlightOption(
                    name=name,
                    mode="transit",
                    origin=origin,
                    destination=destination,
                    departs=departs,
                    arrives=departs + timedelta(seconds=item["duration"]),
                    stops=len(rides) - 1,
                    hours=round(item["duration"] / 3600, 1),
                    price_usd=Decimal(0),
                    price_known=False,  # Google gives no fares. The toolbox looks for one.
                    is_live=True,
                    operator=operator["name"],
                    operator_site=operator.get("link", ""),
                    link=link,
                )
        except (KeyError, IndexError, TypeError, ValueError):
            continue  # local services may have no timetable
    return list(options.values())[:3]


def _read_places(data: dict) -> list[Place]:
    places = []
    for item in data.get("local_results", [])[:MAX_PLACES]:
        hours = item.get("operating_hours") or {}
        if "title" in item:
            places.append(
                Place(
                    name=item["title"],
                    type=item.get("type") or "",
                    rating=item.get("rating"),
                    website=item.get("website") or "",
                    photo=item.get("thumbnail") or "",
                    hours={day: str(text).replace("\u202f", " ") for day, text in hours.items()},
                )
            )
    return places


def _read_web(data: dict) -> list[WebResult]:
    return [
        WebResult(title=item["title"], link=item["link"], snippet=item["snippet"])
        for item in data.get("organic_results", [])
        if item.get("title") and item.get("link") and item.get("snippet")
    ][:MAX_WEB_RESULTS]


def _choose_flights(flights: list[FlightOption]) -> list[FlightOption]:
    """Keep Google's top pick, the three cheapest, the fastest and the cheapest by day."""
    if not flights:
        return []
    by_price = sorted(flights, key=lambda f: (f.price_usd, f.hours))
    same_day = [f for f in by_price if f.arrives.date() == f.departs.date()]
    chosen = [*by_price[:3], flights[0], min(flights, key=lambda f: f.hours), *same_day[:1]]
    unique = {(f.name, f.departs): f for f in chosen}
    return sorted(unique.values(), key=lambda f: f.price_usd)


def _read_hotels(data: dict, city: City, check_in: date, check_out: date) -> list[HotelOption]:
    link = data.get("search_metadata", {}).get("google_hotels_url", "")
    hotels = []
    for item in data.get("properties", []):
        try:
            place = item["gps_coordinates"]
            km = distance_to(city, place["latitude"], place["longitude"])
            if km > MAX_HOTEL_KM:
                continue
            if item.get("type") != "hotel" or item["overall_rating"] < MIN_RATING:
                continue
            hotels.append(
                HotelOption(
                    name=item["name"],
                    tier="budget",  # set below, by comparing prices
                    city=city,
                    price_usd=Decimal(str(item["rate_per_night"]["extracted_lowest"])),
                    check_in=check_in,
                    check_out=check_out,
                    rating=item["overall_rating"],
                    reviews=item.get("reviews") or 0,
                    km_from_centre=round(km, 1),
                    photo=next((i.get("thumbnail", "") for i in item.get("images") or []), ""),
                    is_live=True,
                    link=link,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue  # some results have no price or rating
    return _choose_hotels(hotels)


def _choose_hotels(hotels: list[HotelOption]) -> list[HotelOption]:
    """Keep the cheapest hotel and the best rated ones in each third of the price range.

    The LLM chooses between the cheapest and the best of each third. The rest are extras.
    """
    by_price = sorted(hotels, key=lambda h: h.price_usd)
    chosen, extras = by_price[:1], []
    for number, tier in enumerate(("budget", "mid-range", "comfort")):
        third = by_price[number * len(by_price) // 3 : (number + 1) * len(by_price) // 3]
        for hotel in third:
            hotel.tier = tier
        best = sorted(third, key=lambda h: (-h.rating, h.price_usd))[:HOTELS_PER_TIER]
        chosen += best[:1]
        extras += best[1:]
    main = {hotel.name: hotel for hotel in chosen}
    for hotel in extras:
        hotel.is_extra = hotel.name not in main
    return list(({hotel.name: hotel for hotel in extras} | main).values())


def _per_person(group_price: float, travelers: int) -> Decimal:
    """Google gives one price for everyone."""
    return (Decimal(str(group_price)) / travelers).quantize(Decimal("0.01"), ROUND_HALF_UP)


def _airport_note(code: str, city: City) -> str:
    km = airport_distance_km(code, city)
    if km is None or km <= NOTABLE_AIRPORT_KM:
        return ""
    return f"{code} airport is {km:.0f} km from {city.name}. Travel between them isn't included."
