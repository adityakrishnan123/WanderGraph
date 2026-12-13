"""The tools the research agent may call.

Errors are returned to the LLM as data, so it can correct itself. Everything found is kept
here, so later stages use the real results instead of the LLM's retelling of them.
"""

from datetime import date

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from wandergraph.live_data import DataUnavailableError, Weather, typical_weather
from wandergraph.places import City, find_city, is_city_name, is_nearby
from wandergraph.schemas import TripRequest
from wandergraph.travel_options import FlightOption, HotelOption, TravelProvider


def _country_code() -> str:
    return Field(
        description="Two-letter ISO country code, for example IN.", pattern="^[A-Za-z]{2}$"
    )


class ToolError(Exception):
    """A problem the LLM can act on."""


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchFlights(_Arguments):
    """Find one-way travel between two cities. Search each leg separately, including the return."""

    from_city: str
    from_country_code: str = _country_code()
    to_city: str
    to_country_code: str = _country_code()


class SearchHotels(_Arguments):
    """Find hotels in a city."""

    destination: str = Field(description="The requested destination this stay is for, as written.")
    city: str
    country_code: str = _country_code()


class GetWeather(_Arguments):
    """Get typical weather in a city for the month of the trip."""

    city: str
    country_code: str = _country_code()


class Toolbox:
    def __init__(
        self, request: TripRequest, provider: TravelProvider, client: httpx.Client, today: date
    ):
        self.flights: dict[str, FlightOption] = {}
        self.hotels: dict[str, HotelOption] = {}
        self.weather: dict[int, Weather] = {}
        self._request = request
        self._provider = provider
        self._client = client
        self._today = today
        self._finished: dict[tuple[str, str], dict] = {}
        self._tools = {
            "search_flights": (SearchFlights, self._search_flights),
            "search_hotels": (SearchHotels, self._search_hotels),
            "get_weather": (GetWeather, self._get_weather),
        }

    def specs(self) -> list[dict]:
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
        ]

    def run(self, name: str, arguments: str) -> dict:
        """Run one tool call. This never raises for bad input or a failed service."""
        if name not in self._tools:
            return {"error": f"There is no tool called {name}. Use: {', '.join(self._tools)}."}
        model, function = self._tools[name]
        try:
            parsed = model.model_validate_json(arguments)
        except ValidationError as error:
            details = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in error.errors()
            )
            return {"error": f"Invalid arguments: {details}"}

        key = (name, parsed.model_dump_json().casefold())
        if key not in self._finished:
            try:
                self._finished[key] = function(parsed)
            except (ToolError, DataUnavailableError) as error:
                return {"error": str(error)}  # not saved, so the same call can be retried
        return self._finished[key]

    @property
    def home(self) -> City | None:
        """The city the trip starts from, once a flight from there has been found."""
        for flight in self.flights.values():
            if matches_origin(flight.origin, self._request.origin):
                return flight.origin
        return None

    def flights_out(self) -> list[FlightOption]:
        return [f for f in self.flights.values() if self.home and is_nearby(f.origin, self.home)]

    def flights_back(self) -> list[FlightOption]:
        return [
            f for f in self.flights.values() if self.home and is_nearby(f.destination, self.home)
        ]

    def missing(self) -> list[str]:
        """What must still be found before a plan is possible."""
        gaps = []
        if not self.flights_out():
            gaps.append(f"flights leaving {self._request.origin}")
        if not self.flights_back():
            gaps.append(f"flights back to {self._request.origin}")
        if self._request.duration_days > 1:
            covered = {hotel.destination for hotel in self.hotels.values()}
            gaps += [f"hotels for {d}" for d in self._request.destinations if d not in covered]
        return gaps

    def add_missing_weather(self) -> list[str]:
        """Look up weather the agent skipped, and return the cities that were added."""
        added = []
        for city in {hotel.city.id: hotel.city for hotel in self.hotels.values()}.values():
            if city.id in self.weather:
                continue
            try:
                self._look_up_weather(city)
            except DataUnavailableError:
                continue  # useful, but not worth failing the trip for
            added.append(city.label)
        return added

    def _search_flights(self, args: SearchFlights) -> dict:
        origin = _city(args.from_city, args.from_country_code)
        destination = _city(args.to_city, args.to_country_code)
        found = self._provider.flights(origin, destination)
        for flight in found:
            flight.id = f"F{len(self.flights) + 1}"
            self.flights[flight.id] = flight
        return {"options": [describe_flight(flight) for flight in found]}

    def _search_hotels(self, args: SearchHotels) -> dict:
        names = {name.casefold(): name for name in self._request.destinations}
        destination = names.get(args.destination.casefold())
        if destination is None:
            raise ToolError(f"destination must be one of: {', '.join(self._request.destinations)}.")
        found = self._provider.hotels(_city(args.city, args.country_code))
        for hotel in found:
            hotel.id = f"H{len(self.hotels) + 1}"
            hotel.destination = destination
            self.hotels[hotel.id] = hotel
        return {"options": [describe_hotel(hotel) for hotel in found]}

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
        "stops": flight.stops,
        "hours": flight.hours,
        "usd_per_person": float(flight.price_usd),
    }


def describe_hotel(hotel: HotelOption) -> dict:
    return {
        "id": hotel.id,
        "destination": hotel.destination,
        "city": hotel.city.label,
        "tier": hotel.tier,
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
