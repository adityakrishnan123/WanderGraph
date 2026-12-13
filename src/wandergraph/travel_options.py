"""Flights and hotels.

Real prices need paid or approved APIs, so this ships with a provider that makes sample data.
Its prices grow with distance and never change between runs, which keeps tests repeatable.
To use a real service, write another class with the same two methods.
"""

from decimal import Decimal
from hashlib import sha256
from typing import Literal, Protocol

from pydantic import BaseModel

from wandergraph.places import NEARBY_KM, City, distance_km


class FlightOption(BaseModel):
    id: str = ""  # assigned by the toolbox
    name: str
    mode: Literal["flight", "road"]
    origin: City
    destination: City
    stops: int
    hours: float
    price_usd: Decimal  # one way, per person


class HotelOption(BaseModel):
    id: str = ""
    name: str
    tier: Literal["budget", "mid-range", "comfort"]
    destination: str = ""  # the requested destination this stay is for
    city: City
    price_usd: Decimal  # per night, for a room for two


class TravelProvider(Protocol):
    def flights(self, origin: City, destination: City) -> list[FlightOption]: ...

    def hotels(self, city: City) -> list[HotelOption]: ...


class SampleTravelProvider:
    def flights(self, origin: City, destination: City) -> list[FlightOption]:
        km = distance_km(origin, destination)
        route = {"origin": origin, "destination": destination}
        if km <= NEARBY_KM:
            return [
                FlightOption(
                    name="Sample road transfer",
                    mode="road",
                    stops=0,
                    hours=round(0.5 + km / 50, 1),
                    price_usd=_price(5 + km * 0.1, origin.id, destination.id),
                    **route,
                )
            ]
        base = 35 + km * 0.045
        return [
            FlightOption(
                name="Sample Saver (1 stop)",
                mode="flight",
                stops=1,
                hours=round(4 + km / 800, 1),
                price_usd=_price(base * 0.85, origin.id, destination.id, "saver"),
                **route,
            ),
            FlightOption(
                name="Sample Direct",
                mode="flight",
                stops=0,
                hours=round(1 + km / 800, 1),
                price_usd=_price(base * 1.15, origin.id, destination.id, "direct"),
                **route,
            ),
        ]

    def hotels(self, city: City) -> list[HotelOption]:
        return [
            HotelOption(
                name=f"Sample {tier} hotel in {city.name}",
                tier=tier,
                city=city,
                price_usd=_price(base, city.id, tier),
            )
            for tier, base in (("budget", 25), ("mid-range", 70), ("comfort", 160))
        ]


def _price(base: float, *key: object) -> Decimal:
    """Vary a price by up to 10% either way. The same key always gives the same price."""
    digest = sha256("|".join(map(str, key)).encode()).digest()
    return Decimal(str(round(base * (0.9 + digest[0] / 255 * 0.2), 2)))
