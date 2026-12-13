"""Look up cities offline, so "Goa" never becomes Genoa.

City data comes from GeoNames (CC BY 4.0) through the geonamescache package. airports.csv
lists the airports with scheduled flights, from OurAirports (public domain).
"""

import csv
from functools import lru_cache
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import geonamescache
from pydantic import BaseModel

from wandergraph.grounding import normalize

NEARBY_KM = 100
NOTABLE_AIRPORT_KM = 70  # far enough from the city to be worth mentioning
# The hill station. By population alone, "Manali" would be an industrial suburb of Chennai.
_MANALI = {
    "geonameid": 1263967,
    "name": "Manali",
    "countrycode": "IN",
    "latitude": 32.2574,
    "longitude": 77.17481,
    "population": 8096,
}
FAR_AIRPORT_KM = 300
MAX_AIRPORTS = 5


class City(BaseModel):
    id: int
    name: str
    country_code: str
    latitude: float
    longitude: float

    @property
    def label(self) -> str:
        return f"{self.name}, {self.country_code}"


# Not in the city data, but among the most searched. The position is the middle of the region.
_REGIONS = [
    City(id=-1, name="Goa", country_code="IN", latitude=15.4, longitude=73.95),
    City(id=-2, name="Bali", country_code="ID", latitude=-8.55, longitude=115.2),
]


@lru_cache
def _index() -> dict[tuple[str, str], dict]:
    """Map (country code, any known name) to the largest city with that name."""
    index: dict[tuple[str, str], dict] = {}
    cities = geonamescache.GeonamesCache(min_city_population=15000).get_cities().values()
    for city in sorted(cities, key=lambda c: c["population"], reverse=True):
        for name in (city["name"], *city["alternatenames"]):
            index.setdefault((city["countrycode"], normalize(name)), city)
    index["IN", "manali"] = _MANALI
    return index


def find_city(name: str, country_code: str) -> City | None:
    """Find a city by any of its names. The country is required because names repeat."""
    found = _index().get((country_code.strip().upper(), normalize(name)))
    if not found:
        return None
    return _city(found)


def _city(data: dict) -> City:
    return City(
        id=data["geonameid"],
        name=data["name"],
        country_code=data["countrycode"],
        latitude=data["latitude"],
        longitude=data["longitude"],
    )


def suggest_cities(text: str, limit: int = 6) -> list[City]:
    """The largest cities with a name that starts with this text."""
    start = normalize(text)
    if len(start) < 2:
        return []
    regions = [place for place in _REGIONS if normalize(place.name).startswith(start)]
    # Other spellings only count if typed in full, so "bombay" finds Mumbai.
    found = {
        city["geonameid"]: city
        for (_, name), city in _index().items()
        if name == start or (name.startswith(start) and normalize(city["name"]).startswith(start))
    }
    best = sorted(
        found.values(),
        key=lambda c: (not normalize(c["name"]).startswith(start), -c["population"]),
    )
    return [*regions, *map(_city, best)][:limit]


def find_to_browse(name: str, country_code: str) -> City | None:
    """Find a city, or a region people search for as if it were one."""
    for place in _REGIONS:
        if (place.country_code, normalize(place.name)) == (country_code.upper(), normalize(name)):
            return place
    return find_city(name, country_code)


@lru_cache
def _all_names() -> set[str]:
    return {name for _, name in _index()}


def is_city_name(name: str) -> bool:
    """True if any country has a city with this name."""
    return normalize(name) in _all_names()


def is_in(city: City, destination: str) -> bool | None:
    """Whether a city is part of the destination the user named. None means it can't be checked.

    Regions and small towns, such as Bali or Zermatt, aren't in the city data.
    """
    if normalize(destination) == normalize(country_name(city.country_code)):
        return True
    named = find_city(destination, city.country_code)
    return is_nearby(named, city) if named else None


def country_name(country_code: str) -> str:
    countries = geonamescache.GeonamesCache().get_countries()
    return countries.get(country_code, {}).get("name", country_code)


@lru_cache
def _airports() -> dict[str, tuple[str, int, float, float]]:
    """Map each airport code to its country, size (3 is large) and position."""
    with (Path(__file__).parent / "airports.csv").open(encoding="utf-8") as file:
        return {
            row["iata"]: (
                row["country"],
                int(row["size"]),
                float(row["latitude"]),
                float(row["longitude"]),
            )
            for row in csv.DictReader(file)
        }


def airports_near(city: City) -> list[str]:
    """The airports that serve a city, largest first, or the nearest one if none is close.

    They are all in the city's own country, as crossing a border can need another visa.
    """
    near = [
        (distance_to(city, latitude, longitude), size, code)
        for code, (country, size, latitude, longitude) in _airports().items()
        if country == city.country_code
    ]
    close = [airport for airport in near if airport[0] <= NEARBY_KM]
    if close:
        close.sort(key=lambda airport: (-airport[1], airport[0]))
        return [code for _, _, code in close[:MAX_AIRPORTS]]
    km, _, code = min(near, default=(FAR_AIRPORT_KM + 1, 0, ""))
    return [code] if km <= FAR_AIRPORT_KM else []


def airport_distance_km(code: str, city: City) -> float | None:
    airport = _airports().get(code)
    return distance_to(city, airport[2], airport[3]) if airport else None


def distance_km(a: City, b: City) -> float:
    return distance_to(a, b.latitude, b.longitude)


def distance_to(city: City, latitude: float, longitude: float) -> float:
    lat1, lon1, lat2, lon2 = map(radians, (city.latitude, city.longitude, latitude, longitude))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(h))


def is_nearby(a: City, b: City) -> bool:
    return distance_km(a, b) <= NEARBY_KM
