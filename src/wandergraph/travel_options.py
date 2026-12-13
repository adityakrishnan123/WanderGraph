"""Flights and hotels, and where they come from.

SampleTravelProvider makes up options. Its prices grow with distance and never change, which keeps
tests and evaluations repeatable and free. google_travel.py has the provider with real results.
"""

import re
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from hashlib import sha256
from typing import Literal, Protocol

from pydantic import BaseModel

from wandergraph.places import NEARBY_KM, City, distance_km
from wandergraph.prices import PricedItem

MORNING = time(8)
PARTS_OF_DAY = {"morning": (8, 12), "afternoon": (12, 17), "evening": (17, 23)}
_CLOCK = r"(\d{1,2})(?::(\d\d))?\s*(AM|PM)?"
_OPENING = re.compile(rf"{_CLOCK}\s*[–-]\s*{_CLOCK}", re.I)


class FlightOption(BaseModel):
    id: str = ""  # assigned by the toolbox
    name: str
    mode: Literal["flight", "transit", "road"]
    origin: City
    destination: City
    from_airport: str = ""
    to_airport: str = ""
    departs: datetime  # both times are local
    arrives: datetime
    stops: int
    hours: float
    price_usd: Decimal  # one way, per person
    is_live: bool = False  # false for made-up or estimated options
    price_known: bool = True  # if false, price_usd is 0 and the user must be told
    fare: PricedItem | None = None  # where a train or bus fare comes from
    operator: str = ""
    operator_site: str = ""
    link: str = ""
    note: str = ""  # something the user should know


class HotelOption(BaseModel):
    id: str = ""
    name: str
    tier: Literal["budget", "mid-range", "comfort"]
    destination: str = ""  # the requested destination this stay is for
    city: City
    price_usd: Decimal  # per night, for a room for two
    check_in: date  # the dates this price is for
    check_out: date
    rating: float | None = None  # out of 5
    reviews: int = 0
    km_from_centre: float | None = None
    is_extra: bool = False  # kept as an alternative for the user, not shown to the LLM at first
    is_live: bool = False
    link: str = ""
    photo: str = ""


class Place(BaseModel):
    """A sight or restaurant."""

    name: str
    type: str = ""
    rating: float | None = None
    website: str = ""
    photo: str = ""
    hours: dict[str, str] = {}  # by weekday, in lower case

    @property
    def is_always_open(self) -> bool:
        """Streets, parks and viewpoints that never close don't sell entry tickets."""
        return bool(self.hours) and all("24 hours" in hours for hours in self.hours.values())

    def is_open(self, day: date, part: str) -> bool:
        """False only if the opening hours clearly rule out that part of the day."""
        text = self.hours.get(f"{day:%A}".lower(), "")
        if text.casefold().startswith("closed"):
            return False
        periods = _OPENING.findall(text)
        begins, ends = PARTS_OF_DAY[part]
        return not periods or any(
            opens < ends and closes > begins for opens, closes in map(_opening_hours, periods)
        )


def _opening_hours(period: tuple[str, ...]) -> tuple[float, float]:
    """Turn "6–10 PM" into (18, 22), and "7 PM–2 AM" into (19, 26)."""
    hour, minute, half, end_hour, end_minute, end_half = period

    def clock(hour: str, minute: str, half: str) -> float:
        return int(hour) % 12 + int(minute or 0) / 60 + (12 if half.upper() == "PM" else 0)

    opens = clock(hour, minute, half or end_half)
    closes = clock(end_hour, end_minute, end_half)
    return opens, closes if closes > opens else closes + 24


class TravelProvider(Protocol):
    is_live: bool
    notes: tuple[str, ...]  # what the user must know about these prices

    def flights(
        self,
        origin: City,
        destination: City,
        day: date,
        travelers: int,
        after: time = MORNING,
    ) -> list[FlightOption]: ...

    def hotels(
        self, city: City, check_in: date, check_out: date, travelers: int
    ) -> list[HotelOption]: ...


class SampleTravelProvider:
    is_live = False
    notes = ("Flight and hotel prices are sample data, not real offers.",)

    def flights(
        self,
        origin: City,
        destination: City,
        day: date,
        travelers: int,
        after: time = MORNING,
    ) -> list[FlightOption]:
        km = distance_km(origin, destination)
        if km <= NEARBY_KM:
            return [ground_transfer(origin, destination, day, "Sample road transfer")]
        base = 35 + km * 0.045
        options = (("Saver (1 stop)", 1, 4, 0.85, "saver"), ("Direct", 0, 1, 1.15, "direct"))
        return [
            FlightOption(
                name=f"Sample {name}",
                mode="flight",
                origin=origin,
                destination=destination,
                stops=stops,
                hours=round(extra + km / 800, 1),
                price_usd=_price(base * factor, origin.id, destination.id, key),
                **_assumed_times(day, extra + km / 800),
            )
            for name, stops, extra, factor, key in options
        ]

    def hotels(
        self, city: City, check_in: date, check_out: date, travelers: int
    ) -> list[HotelOption]:
        return [
            HotelOption(
                name=f"Sample {tier} hotel in {city.name}",
                tier=tier,
                city=city,
                price_usd=_price(base, city.id, tier),
                check_in=check_in,
                check_out=check_out,
            )
            for tier, base in (("budget", 25), ("mid-range", 70), ("comfort", 160))
        ]


def ground_transfer(origin: City, destination: City, day: date, name: str) -> FlightOption:
    """Estimate a trip by road or rail, for places too close to fly between."""
    km = distance_km(origin, destination)
    hours = 0.5 + km / 50
    return FlightOption(
        name=name,
        mode="road",
        origin=origin,
        destination=destination,
        stops=0,
        hours=round(hours, 1),
        price_usd=_price(5 + km * 0.1, origin.id, destination.id),
        **_assumed_times(day, hours),
    )


def _assumed_times(day: date, hours: float) -> dict[str, datetime]:
    """A start at 09:00, for options without a real timetable."""
    departs = datetime.combine(day, time(9))
    return {"departs": departs, "arrives": departs + timedelta(hours=hours)}


def _price(base: float, *key: object) -> Decimal:
    """Vary a price by up to 10% either way. The same key always gives the same price."""
    digest = sha256("|".join(map(str, key)).encode()).digest()
    return Decimal(str(round(base * (0.9 + digest[0] / 255 * 0.2), 2)))
