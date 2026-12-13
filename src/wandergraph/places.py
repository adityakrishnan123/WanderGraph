"""Look up cities offline, so "Goa" never becomes Genoa.

City data comes from GeoNames (CC BY 4.0) through the geonamescache package.
"""

from functools import lru_cache
from math import asin, cos, radians, sin, sqrt

import geonamescache
from pydantic import BaseModel

from wandergraph.grounding import normalize

NEARBY_KM = 100


class City(BaseModel):
    id: int
    name: str
    country_code: str
    latitude: float
    longitude: float

    @property
    def label(self) -> str:
        return f"{self.name}, {self.country_code}"


@lru_cache
def _index() -> dict[tuple[str, str], dict]:
    """Map (country code, any known name) to the largest city with that name."""
    index: dict[tuple[str, str], dict] = {}
    cities = geonamescache.GeonamesCache(min_city_population=15000).get_cities().values()
    for city in sorted(cities, key=lambda c: c["population"], reverse=True):
        for name in (city["name"], *city["alternatenames"]):
            index.setdefault((city["countrycode"], normalize(name)), city)
    return index


def find_city(name: str, country_code: str) -> City | None:
    """Find a city by any of its names. The country is required because names repeat."""
    found = _index().get((country_code.strip().upper(), normalize(name)))
    if not found:
        return None
    return City(
        id=found["geonameid"],
        name=found["name"],
        country_code=found["countrycode"],
        latitude=found["latitude"],
        longitude=found["longitude"],
    )


@lru_cache
def _all_names() -> set[str]:
    return {name for _, name in _index()}


def is_city_name(name: str) -> bool:
    """True if any country has a city with this name."""
    return normalize(name) in _all_names()


def distance_km(a: City, b: City) -> float:
    lat1, lon1, lat2, lon2 = map(radians, (a.latitude, a.longitude, b.latitude, b.longitude))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(h))


def is_nearby(a: City, b: City) -> bool:
    return distance_km(a, b) <= NEARBY_KM
