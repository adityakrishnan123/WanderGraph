"""The tools the research agents may call.

Errors are returned to the LLM as data, so it can correct itself. Everything found is kept
here, so later stages use the real results instead of the LLM's retelling of them.

The hotel agents run at the same time, so whatever they share is changed under a lock. The
searches themselves run outside it, so that they can overlap.
"""

import threading
from collections.abc import Collection
from datetime import date, time, timedelta

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from wandergraph.live_data import DataUnavailableError, Weather, typical_weather
from wandergraph.places import City, distance_km, find_city, is_city_name, is_in, is_nearby
from wandergraph.prices import PriceFinder, PriceQuestion
from wandergraph.schemas import TripRequest
from wandergraph.travel_options import (
    MORNING,
    FlightOption,
    HotelOption,
    Place,
    TravelProvider,
)

AFTERNOON = time(15)  # don't leave for home early on the last day


def _country_code() -> str:
    return Field(
        description="Two-letter ISO country code, for example IN.", pattern="^[A-Za-z]{2}$"
    )


class ToolError(Exception):
    """A problem the LLM can act on."""


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchFlights(_Arguments):
    """Find flights, trains and buses between two cities on one date. Search each leg separately."""

    from_city: str
    from_country_code: str = _country_code()
    to_city: str
    to_country_code: str = _country_code()
    travel_date: date = Field(description="Departure date, YYYY-MM-DD.")


class SearchHotels(_Arguments):
    """Find hotels in a city for the nights you will really be there."""

    destination: str = Field(description="The requested destination this stay is for, as written.")
    city: str
    country_code: str = _country_code()
    check_in: date = Field(description="YYYY-MM-DD. The day the flight there arrives.")
    check_out: date = Field(description="YYYY-MM-DD. The day the next flight leaves.")


class GetWeather(_Arguments):
    """Get typical weather in a city for the month of the trip."""

    city: str
    country_code: str = _country_code()


class Toolbox:
    def __init__(
        self,
        request: TripRequest,
        provider: TravelProvider,
        client: httpx.Client,
        today: date,
        prices: PriceFinder | None = None,
    ):
        self.prices = prices  # only with real data
        self.sights: dict[int, list[Place]] = {}  # by city
        self.restaurants: dict[int, list[Place]] = {}
        self.flights: dict[str, FlightOption] = {}
        self.hotels: dict[str, HotelOption] = {}
        self.weather: dict[int, Weather] = {}
        self.failures: list[str] = []  # services that failed, to explain missing options
        self.start = request.start_date or date.fromisoformat(f"{request.travel_month}-01")
        self.end = self.start + timedelta(days=request.duration_days - 1)
        self._request = request
        self._provider = provider
        self._client = client
        self._today = today
        self._finished: dict[tuple[str, str], dict] = {}
        self._lock = threading.RLock()
        self._tools = {
            "search_flights": (SearchFlights, self._search_flights),
            "search_hotels": (SearchHotels, self._search_hotels),
            "get_weather": (GetWeather, self._get_weather),
        }

    def specs(self, names: Collection[str] | None = None) -> list[dict]:
        """The tools an agent is offered: all of them, or only those named."""
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": model.__doc__,
                    "parameters": model.model_json_schema(),
                },
            }
            for name, (model, _) in self._tools.items()
            if names is None or name in names
        ]

    def run(self, name: str, arguments: str, allowed: Collection[str] | None = None) -> dict:
        """Run one tool call. This never raises for bad input or a failed service."""
        usable = [tool for tool in self._tools if allowed is None or tool in allowed]
        if name not in usable:
            return {"error": f"There is no tool called {name}. Use: {', '.join(usable)}."}
        model, function = self._tools[name]
        try:
            parsed = model.model_validate_json(arguments)
        except ValidationError as error:
            details = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in error.errors()
            )
            return {"error": f"Invalid arguments: {details}"}

        key = (name, parsed.model_dump_json().casefold())
        with self._lock:
            if key in self._finished:
                return self._finished[key]
        try:
            result = function(parsed)
        except (ToolError, DataUnavailableError) as error:
            with self._lock:
                if isinstance(error, DataUnavailableError) and str(error) not in self.failures:
                    self.failures.append(str(error))
            return {"error": str(error)}  # not saved, so the same call can be retried
        with self._lock:
            return self._finished.setdefault(key, result)

    @property
    def home(self) -> City | None:
        """The city the trip starts from, once a flight from there has been found."""
        for flight in self.flights.values():
            if matches_origin(flight.origin, self._request.origin):
                return flight.origin
        return None

    def flights_out(self) -> list[FlightOption]:
        return [
            f
            for f in self.flights.values()
            if self.home and is_nearby(f.origin, self.home) and f.departs.date() == self.start
        ]

    def flights_back(self) -> list[FlightOption]:
        return [
            f
            for f in self.flights.values()
            if self.home and is_nearby(f.destination, self.home) and f.departs.date() == self.end
        ]

    def missing(self) -> list[str]:
        """What must still be found before a plan is possible."""
        return self.missing_travel() + self.missing_hotels()

    def missing_travel(self) -> list[str]:
        gaps = []
        if not self.flights_out():
            gaps.append(f"flights leaving {self._request.origin} on {self.start}")
        if not self.flights_back():
            gaps.append(f"flights back to {self._request.origin} on {self.end}")
        return gaps

    def missing_hotels(self, destination: str | None = None) -> list[str]:
        """Destinations without a hotel, or only the one named."""
        if self._request.duration_days == 1:
            return []
        with self._lock:
            covered = {hotel.destination for hotel in self.hotels.values()}
        wanted = [destination] if destination else self._request.destinations
        return [f"hotels for {d}" for d in wanted if d not in covered]

    def add_missing_weather(self, destination: str | None = None) -> list[str]:
        """Look up weather for cities with a hotel, or only those for one destination.

        Returns the cities that were added.
        """
        with self._lock:
            hotels = [h for h in self.hotels.values() if destination in (None, h.destination)]
        added = []
        for city in {hotel.city.id: hotel.city for hotel in hotels}.values():
            if city.id in self.weather:
                continue
            try:
                self._look_up_weather(city)
            except DataUnavailableError:
                continue  # useful, but not worth failing the trip for
            added.append(city.label)
        return added

    def add_places(self) -> None:
        """Find real sights and restaurants in every city with a hotel, or near the only stop."""
        if not self.prices:
            return
        cities = {hotel.city.id: hotel.city for hotel in self.hotels.values()}
        if not cities:
            cities = {f.destination.id: f.destination for f in self.flights_out()}
        diet = " ".join(self._request.dietary_needs)
        for city in cities.values():
            for found, kind in (
                (self.sights, "tourist attractions"),
                (self.restaurants, f"{diet} restaurants".strip()),
            ):
                if city.id in found:
                    continue
                try:
                    found[city.id] = self._provider.places(kind, city)
                except DataUnavailableError:
                    found[city.id] = []  # the plan is still possible without them

    def place(self, name: str) -> Place | None:
        for places in (*self.sights.values(), *self.restaurants.values()):
            for place in places:
                if place.name.casefold() == name.strip().casefold():
                    return place
        return None

    def photos(self) -> dict[str, str]:
        """Photos by name, for every place and hotel found."""
        groups = (*self.sights.values(), *self.restaurants.values(), self.hotels.values())
        return {each.name: each.photo for group in groups for each in group if each.photo}

    def _add_fares(self, options: list[FlightOption]) -> None:
        """Trains and buses come without a fare, so look for one with a source."""
        rides = [option for option in options if option.mode == "transit"]
        if not rides or not self.prices:
            return
        questions = {
            ride.operator: PriceQuestion(
                label=f"{ride.operator} from {ride.origin.name} to {ride.destination.name}",
                query=f"{ride.origin.name} to {ride.destination.name} {ride.operator} ticket price",
                city=ride.destination.name,
                official_site=ride.operator_site,
            )
            for ride in rides
        }
        fares = self.prices.find(list(questions.values()))
        for ride in rides:
            ride.fare = fares[questions[ride.operator].label]
            if ride.fare.best:
                ride.price_usd, ride.price_known = ride.fare.best.usd, True

    def _search_flights(self, args: SearchFlights) -> dict:
        origin = _city(args.from_city, args.from_country_code)
        destination = _city(args.to_city, args.to_country_code)
        self._check_dates(args.travel_date)
        going_home = matches_origin(destination, self._request.origin)
        found = self._provider.flights(
            origin,
            destination,
            args.travel_date,
            self._request.travelers,
            AFTERNOON if going_home and args.travel_date == self.end else MORNING,
        )
        self._add_fares(found)
        if not found:
            raise ToolError(
                f"No flights from {origin.label} to {destination.label} on {args.travel_date}. "
                "Try a larger city nearby."
            )
        with self._lock:
            for flight in found:
                flight.id = f"F{len(self.flights) + 1}"
                self.flights[flight.id] = flight
        return {"options": [describe_flight(flight) for flight in found]}

    def _search_hotels(self, args: SearchHotels) -> dict:
        names = {name.casefold(): name for name in self._request.destinations}
        destination = names.get(args.destination.casefold())
        if destination is None:
            raise ToolError(f"destination must be one of: {', '.join(self._request.destinations)}.")
        self._check_dates(args.check_in, args.check_out)
        if args.check_in >= args.check_out:
            raise ToolError("check_out must be after check_in.")
        city = _city(args.city, args.country_code)
        if is_in(city, destination) is False:
            km = distance_km(city, find_city(destination, city.country_code))
            raise ToolError(
                f"{city.label} is {km:.0f} km from {destination}. Search in {destination} itself."
            )
        found = self._provider.hotels(city, args.check_in, args.check_out, self._request.travelers)
        if not found:
            raise ToolError(f"No hotels found in {city.label}. Try a larger city nearby.")
        self._keep_hotels(found, destination)
        return {"options": [describe_hotel(hotel) for hotel in found if not hotel.is_extra]}

    def _keep_hotels(self, found: list[HotelOption], destination: str) -> None:
        with self._lock:
            for hotel in sorted(found, key=lambda h: h.is_extra):
                hotel.id = f"H{len(self.hotels) + 1}"
                hotel.destination = destination
                self.hotels[hotel.id] = hotel

    def hotel_on_other_dates(
        self, hotel: HotelOption, check_in: date, check_out: date
    ) -> HotelOption:
        """The same hotel priced for other dates, or the closest in price if it has no rooms."""
        found = [
            other
            for other in self.hotels.values()
            if (other.city.id, other.destination) == (hotel.city.id, hotel.destination)
            and (other.check_in, other.check_out) == (check_in, check_out)
        ]
        if not found:
            found = self._provider.hotels(hotel.city, check_in, check_out, self._request.travelers)
            self._keep_hotels(found, hotel.destination)
        if not found:
            raise DataUnavailableError("No hotels were found for the new dates.")
        return min(found, key=lambda h: (h.name != hotel.name, abs(h.price_usd - hotel.price_usd)))

    def _check_dates(self, *days: date) -> None:
        if any(not self.start <= day <= self.end for day in days):
            raise ToolError(f"Dates must be from {self.start} to {self.end}.")

    def _get_weather(self, args: GetWeather) -> dict:
        return self._look_up_weather(_city(args.city, args.country_code)).model_dump()

    def _look_up_weather(self, city: City) -> Weather:
        month = int(self._request.travel_month[-2:])
        self.weather[city.id] = typical_weather(city, month, self._today, self._client)
        return self.weather[city.id]


def matches_origin(city: City, origin: str) -> bool:
    """True if this city is the one the user named.

    If the user named a region such as "Kerala", any city is accepted, as it can't be checked.
    """
    named = find_city(origin, city.country_code)
    return named.id == city.id if named else not is_city_name(origin)


def describe_flight(flight: FlightOption) -> dict:
    return {
        "id": flight.id,
        "mode": flight.mode,
        "from": flight.origin.label,
        "to": flight.destination.label,
        "option": flight.name,
        "departs": f"{flight.departs:%Y-%m-%d %H:%M}",
        "arrives": f"{flight.arrives:%Y-%m-%d %H:%M}",
        "stops": flight.stops,
        "hours": flight.hours,
        "usd_per_person": float(flight.price_usd) if flight.price_known else "not found",
    }


def describe_hotel(hotel: HotelOption) -> dict:
    return {
        "id": hotel.id,
        "destination": hotel.destination,
        "city": hotel.city.label,
        "name": hotel.name,
        "tier": hotel.tier,
        "rating": hotel.rating,
        "check_in": str(hotel.check_in),
        "check_out": str(hotel.check_out),
        "usd_per_room_per_night": float(hotel.price_usd),
    }


def _city(name: str, country_code: str) -> City:
    city = find_city(name, country_code)
    if city is None:
        raise ToolError(
            f"No city called {name!r} in {country_code.upper()}. For a country, region or island, "
            "use its main city. Otherwise check the spelling and country code."
        )
    return city
