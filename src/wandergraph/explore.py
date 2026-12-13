"""Browse hotels, sights, tours and restaurants, with photos, reviews and prices by booking site.

Everything comes from Google through SerpApi and is saved on disk for a while. New searches have a
daily limit, as the free plan allows 250 a month and planning a trip needs about 10.
"""

import base64
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import date
from statistics import mean, median
from typing import Literal

import httpx
from pydantic import BaseModel, SecretStr

from wandergraph.google_travel import MAX_HOTEL_KM, SerpApiProvider
from wandergraph.live_data import DataUnavailableError
from wandergraph.places import City, country_name, distance_to

LISTING_HOURS = 7 * 24
MAX_PHOTOS = 12
MAX_REVIEW_PHOTOS = 6
TOP_PICKS = 3
TOP_PICK_RATING = 4.5
TOP_PICK_REVIEWS = 100
PHOTO_HOSTS = (".googleusercontent.com", ".gstatic.com")

Kind = Literal["hotels", "sights", "tours", "restaurants"]
Sort = Literal["relevant", "newest", "highest", "lowest"]

# What to search for. The first topic is the default.
TOPICS: dict[str, dict[str, str]] = {
    "sights": {
        "Top sights": "tourist attractions",
        "Museums": "museums",
        "Nature": "parks and nature spots",
        "Beaches": "beaches",
        "Temples & churches": "famous temples, mosques and churches",
        "Shopping": "markets and shopping streets",
    },
    "tours": {
        "All tours": "tours and experiences",
        "Food tours": "food tours",
        "Adventure": "adventure sports and activities",
        "Boat trips": "boat tours and cruises",
    },
    "restaurants": {
        "All": "restaurants",
        "Vegetarian": "vegetarian restaurants",
        "Local food": "traditional local food restaurants",
        "Cafes": "cafes",
        "Fine dining": "fine dining restaurants",
    },
}
_SORTS = {
    "relevant": "qualityScore",
    "newest": "newestFirst",
    "highest": "ratingHigh",
    "lowest": "ratingLow",
}


class Listing(BaseModel):
    id: str  # Google's number for a place, or its token for a hotel
    kind: Kind
    name: str
    type: str = ""
    rating: float | None = None
    reviews: int = 0
    top_pick: bool = False
    photo: str = ""
    address: str = ""
    description: str = ""
    website: str = ""
    km_from_centre: float | None = None
    price_text: str = ""  # restaurants, as Google shows it
    price_from: float | None = None  # its lowest number, for sorting and filtering
    night_usd: float | None = None  # hotels, for two guests, with taxes if Google knows them
    stars: int | None = None
    amenities: list[str] = []


class Offer(BaseModel):
    """What one booking site charges for a hotel."""

    site: str
    link: str
    official: bool = False
    night_usd: float
    total_usd: float


class ReviewTopic(BaseModel):
    name: str
    mentions: int
    positive: int | None = None


class Hotel(BaseModel):
    name: str
    description: str = ""
    type: str = ""
    address: str = ""
    website: str = ""
    rating: float | None = None
    reviews: int = 0
    stars: int | None = None
    check_in_time: str = ""
    check_out_time: str = ""
    photos: list[str] = []
    amenities: list[str] = []
    rating_counts: dict[int, int] = {}  # how many people gave 5 stars, 4 stars and so on
    topics: list[ReviewTopic] = []
    offers: list[Offer] = []  # cheapest first
    place_id: str = ""  # for reading its reviews


class Review(BaseModel):
    author: str
    rating: float
    when: str
    text: str
    photos: list[str] = []
    likes: int = 0
    link: str = ""


class ReviewPage(BaseModel):
    name: str = ""
    rating: float | None = None
    total: int = 0
    topics: list[ReviewTopic] = []
    reviews: list[Review] = []
    next_page: str = ""


class Explorer:
    def __init__(self, api_key: SecretStr | None, client: httpx.Client, searches_per_day: int):
        self._key = api_key
        self._client = client
        self._limit = searches_per_day
        self._searches: deque[float] = deque()  # in the last 24 hours
        self._lock = threading.Lock()

    def hotels(self, city: City, check_in: date, check_out: date, guests: int) -> list[Listing]:
        return self._provider().cached(
            Listing,
            _hotel_search(city, check_in, check_out, guests),
            lambda data: _top_picks(_read_hotels(data, city)),
        )

    def hotel(
        self, token: str, city: City, check_in: date, check_out: date, guests: int
    ) -> Hotel | None:
        params = _hotel_search(city, check_in, check_out, guests) | {"property_token": token}
        return _only(self._provider().cached(Hotel, params, lambda data: _read_hotel(data, token)))

    def places(self, city: City, kind: Kind, topic: str) -> list[Listing]:
        topics = TOPICS[kind]
        what = topics.get(topic) or next(iter(topics.values()))
        params = {
            "engine": "google_local",
            "q": f"{what} in {city.name}, {country_name(city.country_code)}",
        }
        return self._provider().cached(
            Listing, params, lambda data: _top_picks(_read_places(data, city, kind)), LISTING_HOURS
        )

    def reviews(
        self, place_id: str, words: str = "", sort: Sort = "relevant", page: str = ""
    ) -> ReviewPage | None:
        params = {"engine": "google_maps_reviews", "data_id": f"0x0:0x{int(place_id):x}"}
        if words:
            params["query"] = words  # Google ignores the order when searching
        elif sort != "relevant":
            params["sort_by"] = _SORTS[sort]
        if page:
            params["next_page_token"] = page
        return _only(self._provider().cached(ReviewPage, params, _read_reviews, LISTING_HOURS))

    def _provider(self) -> SerpApiProvider:
        if not self._key:
            raise DataUnavailableError("Browsing needs a SerpApi key on this server.")
        return SerpApiProvider(self._key, self._client, before_search=self._count)

    def _count(self) -> None:
        """Called before each search that isn't saved yet."""
        with self._lock:
            now = time.monotonic()
            while self._searches and now - self._searches[0] > 24 * 3600:
                self._searches.popleft()
            if len(self._searches) >= self._limit:
                raise DataUnavailableError(
                    "Today's free searches are used up. Pages opened recently still work."
                )
            self._searches.append(now)


def place_id_of(token: str) -> str:
    """Google's place number, which is the first field in a hotel token. Empty if it isn't there."""
    try:
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
    except ValueError:
        return ""
    if len(raw) < 4 or raw[0] != 0x0A or raw[2] != 0x08:
        return ""
    number = 0
    for position, byte in enumerate(raw[3:13]):
        number |= (byte & 0x7F) << (7 * position)
        if byte < 0x80:
            return str(number) if number < 2**64 else ""
    return ""


def web_link(link: object) -> str:
    """Links come from search results, so anything but a web address is dropped."""
    return link if isinstance(link, str) and re.match(r"https?://", link, re.I) else ""


def photo_link(link: object) -> str:
    """Only photos on Google's servers, as the page's security policy blocks any others."""
    try:
        url = httpx.URL(link) if isinstance(link, str) else None
    except httpx.InvalidURL:
        return ""
    return str(link) if url and url.scheme == "https" and url.host.endswith(PHOTO_HOSTS) else ""


def _hotel_search(city: City, check_in: date, check_out: date, guests: int) -> dict:
    return {
        "engine": "google_hotels",
        "q": f"hotels in {city.name}, {country_name(city.country_code)}",
        "check_in_date": check_in.isoformat(),
        "check_out_date": check_out.isoformat(),
        "adults": guests,
        "view": "explore",  # SerpApi ignores this. It keeps these apart from the planner's results.
    }


def _read_hotels(data: dict, city: City) -> list[Listing]:
    def read(item: dict) -> Listing | None:
        place = item["gps_coordinates"]
        km = distance_to(city, place["latitude"], place["longitude"])
        if km > MAX_HOTEL_KM:
            return None  # another place with the same name
        rating = item.get("overall_rating")
        return Listing(
            id=item["property_token"],
            kind="hotels",
            name=item["name"],
            type="Holiday home" if item.get("type") == "vacation rental" else "Hotel",
            rating=round(rating, 1) if rating else None,
            reviews=item.get("reviews") or 0,
            photo=next(iter(_photos(item, "thumbnail")), ""),
            description=item.get("description") or "",
            km_from_centre=round(km, 1),
            night_usd=(item.get("rate_per_night") or {}).get("extracted_lowest"),
            stars=item.get("extracted_hotel_class"),
            amenities=item.get("amenities") or [],
        )

    return _read_all(data.get("properties"), read)


def _read_hotel(data: dict, token: str) -> list[Hotel]:
    def offer(item: dict) -> Offer:
        return Offer(
            site=item["source"],
            link=web_link(item.get("link")),
            official=bool(item.get("official")),
            night_usd=item["rate_per_night"]["extracted_lowest"],
            total_usd=item["total_rate"]["extracted_lowest"],
        )

    def topic(item: dict) -> ReviewTopic:
        return ReviewTopic(
            name=item["name"], mentions=item["total_mentioned"], positive=item["positive"]
        )

    if not data.get("name"):
        return []
    cheapest: dict[str, Offer] = {}
    found = _read_all([*(data.get("prices") or []), *(data.get("featured_prices") or [])], offer)
    for each in sorted(found, key=lambda o: (o.total_usd, not o.official)):
        cheapest.setdefault(each.site.casefold(), each)
    rating = data.get("overall_rating")
    return [
        Hotel(
            name=data["name"],
            description=data.get("description") or "",
            type=data.get("hotel_class") or "",
            address=data.get("address") or "",
            website=web_link(data.get("link")),
            rating=round(rating, 1) if rating else None,
            reviews=data.get("reviews") or 0,
            stars=data.get("extracted_hotel_class"),
            check_in_time=data.get("check_in_time") or "",
            check_out_time=data.get("check_out_time") or "",
            photos=_photos(data, "original_image")[:MAX_PHOTOS],
            amenities=data.get("amenities") or [],
            rating_counts={r["stars"]: r["count"] for r in data.get("ratings") or []},
            topics=_read_all(data.get("reviews_breakdown"), topic),
            offers=list(cheapest.values()),
            place_id=place_id_of(token),
        )
    ]


def _read_places(data: dict, city: City, kind: Kind) -> list[Listing]:
    def read(item: dict) -> Listing | None:
        place = item.get("gps_coordinates") or {}
        km = None
        if "latitude" in place and "longitude" in place:
            km = round(distance_to(city, place["latitude"], place["longitude"]), 1)
            if km > MAX_HOTEL_KM:
                return None
        price = (item.get("price") or "").replace("\xa0", " ")
        number = re.search(r"\d[\d,.]*", price)
        return Listing(
            id=str(int(item["place_id"])),
            kind=kind,
            name=item["title"],
            type=item.get("type") or "",
            rating=item.get("rating"),
            reviews=item.get("reviews") or 0,
            photo=photo_link(item.get("thumbnail_large") or item.get("thumbnail")),
            address=item.get("address") or "",
            description=item.get("description") or "",
            website=web_link((item.get("links") or {}).get("website")),
            km_from_centre=km,
            price_text=price,
            price_from=float(number[0].replace(",", "").rstrip(".")) if number else None,
        )

    return _read_all(data.get("local_results"), read)


def _read_reviews(data: dict) -> list[ReviewPage]:
    def review(item: dict) -> Review:
        return Review(
            author=item["user"]["name"],
            rating=item["rating"],
            when=item.get("date") or "",
            text=item.get("snippet") or "",
            photos=[p for p in map(photo_link, item.get("images") or []) if p][:MAX_REVIEW_PHOTOS],
            likes=item.get("likes") or 0,
            link=web_link(item.get("link")),
        )

    place = data.get("place_info") or {}
    return [
        ReviewPage(
            name=place.get("title") or "",
            rating=place.get("rating"),
            total=place.get("reviews") or 0,
            topics=_read_all(
                data.get("topics"),
                lambda item: ReviewTopic(name=item["keyword"], mentions=item["mentions"]),
            ),
            reviews=_read_all(data.get("reviews"), review),
            next_page=(data.get("serpapi_pagination") or {}).get("next_page_token") or "",
        )
    ]


def _read_all[T](items: list[dict] | None, read: Callable[[dict], T | None]) -> list[T]:
    """Read what is complete and skip the rest, as some results lack a name or price."""
    found = []
    for item in items or []:
        try:
            if (one := read(item)) is not None:
                found.append(one)
        except (KeyError, TypeError, ValueError):
            continue
    return found


def _photos(item: dict, size: str) -> list[str]:
    return [link for image in item.get("images") or [] if (link := photo_link(image.get(size)))]


def _top_picks(listings: list[Listing]) -> list[Listing]:
    """Mark the best of these results.

    A few perfect reviews shouldn't beat thousands of very good ones, so each rating is pulled
    towards the average, more so for places with few reviews.
    """
    rated = [each for each in listings if each.rating and each.reviews]
    if len(rated) <= TOP_PICKS:
        return listings
    average, usual = mean(each.rating for each in rated), median(each.reviews for each in rated)

    def score(each: Listing) -> float:
        return (each.rating * each.reviews + average * usual) / (each.reviews + usual)

    good = [
        each
        for each in rated
        if each.rating >= TOP_PICK_RATING and each.reviews >= TOP_PICK_REVIEWS
    ]
    for each in sorted(good, key=score, reverse=True)[:TOP_PICKS]:
        each.top_pick = True
    return listings


def _only[T](found: list[T]) -> T | None:
    return found[0] if found else None
