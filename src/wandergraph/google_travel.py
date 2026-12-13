"""Real flights and hotels from Google Flights and Google Hotels, through SerpApi.

SerpApi's free plan allows 250 searches a month, so results are kept on disk for a few hours and
each trip has a limit. If a search fails, this says so. It never fills in made-up options.
"""

import json
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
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
from wandergraph.travel_options import FlightOption, HotelOption, ground_transfer

SEARCH_URL = "https://serpapi.com/search.json"
CACHE_HOURS = 12
MAX_SEARCHES_PER_TRIP = 12
GROUND_ONLY_KM = 150  # closer than this, people go by road or rail
GROUND_FALLBACK_KM = 500
GROUND_NAME = "Road or rail (estimated price)"
MIN_RATING = 3.5
MAX_HOTEL_KM = 60  # further than this, Google found another place with the same name
DAYS_ON_SALE = 330  # airlines sell seats about 11 months ahead


class SerpApiProvider:
    is_live = True
    notes = (
        f"Flights and hotels are real results from Google, checked in the last {CACHE_HOURS} "
        "hours. Prices change, so confirm them before you book.",
        "Fares are separate one-way tickets. A return ticket may be cheaper.",
        "Hotel prices are for a room for two, and taxes may be extra.",
    )

    def __init__(self, api_key: SecretStr, client: httpx.Client, cache: Path | None = None):
        self._key = api_key
        self._client = client
        self._cache = cache or Path.home() / ".wandergraph" / "cache"
        self._searches = 0

    def flights(
        self, origin: City, destination: City, day: date, travelers: int
    ) -> list[FlightOption]:
        km = distance_km(origin, destination)
        if km <= GROUND_ONLY_KM:
            return [ground_transfer(origin, destination, day, GROUND_NAME)]

        leave, arrive = airports_near(origin), airports_near(destination)
        found: list[FlightOption] = []
        if leave and arrive:
            params = {
                "engine": "google_flights",
                "departure_id": ",".join(leave),
                "arrival_id": ",".join(arrive),
                "outbound_date": day.isoformat(),
                "type": 2,  # one way
                "adults": travelers,
            }
            found = self._cached(
                FlightOption,
                params,
                lambda data: _read_flights(data, origin, destination, travelers),
            )
        if not found and km <= GROUND_FALLBACK_KM:
            return [ground_transfer(origin, destination, day, GROUND_NAME)]
        return found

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
        return self._cached(
            HotelOption, params, lambda data: _read_hotels(data, city, check_in, check_out)
        )

    def _cached[T: BaseModel](
        self, model: type[T], params: dict, read: Callable[[dict], list[T]]
    ) -> list[T]:
        name = sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:32]
        file = self._cache / f"{name}.json"
        options = TypeAdapter(list[model])
        try:
            if time.time() - file.stat().st_mtime < CACHE_HOURS * 3600:
                return options.validate_json(file.read_bytes())
        except (OSError, ValueError):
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
            raise DataUnavailableError("This trip has used all its flight and hotel searches.")
        self._searches += 1
        options = {"currency": "USD", "hl": "en", "api_key": self._key.get_secret_value()}
        try:
            data = get_json(self._client, SEARCH_URL, params | options, timeout=60)
        except DataUnavailableError as error:
            raise DataUnavailableError(
                "The flight and hotel search failed. Check the SerpApi key, and whether the "
                "free monthly searches are used up."
            ) from error
        problem = str(data.get("error", ""))
        if problem and "any results" not in problem:
            raise DataUnavailableError("The flight and hotel search returned an error.")
        return data


def last_day_on_sale(today: date) -> date:
    return today + timedelta(days=DAYS_ON_SALE)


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
            if distance_to(city, place["latitude"], place["longitude"]) > MAX_HOTEL_KM:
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
                    is_live=True,
                    link=link,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue  # some results have no price or rating
    return _choose_hotels(hotels)


def _choose_hotels(hotels: list[HotelOption]) -> list[HotelOption]:
    """Keep the cheapest hotel, and the best rated one in each third of the price range."""
    by_price = sorted(hotels, key=lambda h: h.price_usd)
    chosen = by_price[:1]
    for number, tier in enumerate(("budget", "mid-range", "comfort")):
        third = by_price[number * len(by_price) // 3 : (number + 1) * len(by_price) // 3]
        for hotel in third:
            hotel.tier = tier
        if third:
            chosen.append(max(third, key=lambda h: (h.rating, -h.price_usd)))
    return list({hotel.name: hotel for hotel in chosen}.values())


def _per_person(group_price: float, travelers: int) -> Decimal:
    """Google gives one price for everyone."""
    return (Decimal(str(group_price)) / travelers).quantize(Decimal("0.01"), ROUND_HALF_UP)


def _airport_note(code: str, city: City) -> str:
    km = airport_distance_km(code, city)
    if km is None or km <= NOTABLE_AIRPORT_KM:
        return ""
    return f"{code} airport is {km:.0f} km from {city.name}. Travel between them isn't included."
