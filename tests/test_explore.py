"""Browsing, with answers shaped like SerpApi's, offline."""

from datetime import date, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from wandergraph import google_travel
from wandergraph import web as server
from wandergraph.config import Settings
from wandergraph.explore import Explorer, photo_link, place_id_of
from wandergraph.live_data import DataUnavailableError
from wandergraph.places import find_city, find_to_browse, suggest_cities

PHOTO = "https://lh3.googleusercontent.com/photo"
TOKEN = "ChoI8d75yLWTmdz3ARoNL2cvMTFrM3hieDJ4NhAB"
IN, OUT = date.today() + timedelta(days=30), date.today() + timedelta(days=32)
STAY = {"city": "Singapore,SG", "check_in": str(IN), "check_out": str(OUT)}
SINGAPORE = find_city("Singapore", "SG")


def place(name, rating=4.6, reviews=1000, **changes) -> dict:
    return {
        "title": name,
        "place_id": "10448634249813420550",
        "rating": rating,
        "reviews": reviews,
        "thumbnail_large": PHOTO,
        "gps_coordinates": {"latitude": 1.28, "longitude": 103.84},
    } | changes


def price(site, night, **changes) -> dict:
    return {
        "source": site,
        "link": f"https://example.com/{site}",
        "rate_per_night": {"extracted_lowest": night},
        "total_rate": {"extracted_lowest": night * 2},
    } | changes


HOTEL = {
    "type": "hotel",
    "name": "Owen House",
    "property_token": TOKEN,
    "gps_coordinates": {"latitude": 1.31, "longitude": 103.85},
    "rate_per_night": {"extracted_lowest": 102},
    "overall_rating": 4.1234,
    "reviews": 527,
    "images": [{"thumbnail": PHOTO, "original_image": PHOTO}],
    "amenities": ["Free Wi-Fi"],
    "extracted_hotel_class": 4,
}
REVIEW = {
    "user": {"name": "Asha"},
    "rating": 5.0,
    "date": "a week ago",
    "snippet": "Fast wifi",
    "images": [PHOTO, "https://tracker.example/p.gif"],
    "link": "javascript:alert(1)",
}


class Google:
    """Answers like SerpApi and keeps the searches it was asked for."""

    def __init__(self, **answers):
        self.answers = {
            "google_hotels": {"properties": [HOTEL]},
            "google_local": {"local_results": [place("Zoo")]},
            "google_maps_reviews": {
                "place_info": {"title": "Owen House", "rating": 4.1, "reviews": 527},
                "topics": [{"keyword": "wifi", "mentions": 12}],
                "reviews": [REVIEW],
                "serpapi_pagination": {"next_page_token": "more"},
            },
        } | answers
        self.searches = []

    def __call__(self, request):
        params = dict(request.url.params)
        self.searches.append(params)
        return httpx.Response(200, json=self.answers[params["engine"]])


@pytest.fixture
def explore(monkeypatch, tmp_path):
    monkeypatch.setattr(google_travel.Path, "home", lambda: tmp_path)

    def run(google=None, limit=10, key="test-key"):
        google = google or Google()
        client = httpx.Client(transport=httpx.MockTransport(google))
        return Explorer(SecretStr(key) if key else None, client, limit), google

    return run


@pytest.fixture
def browser(monkeypatch, tmp_path):
    monkeypatch.setattr(google_travel.Path, "home", lambda: tmp_path)

    def run(google=None, **settings):
        client = httpx.Client(transport=httpx.MockTransport(google or Google()))
        monkeypatch.setattr(server, "new_client", lambda: client)
        options = {"gemini_api_key": "test-key", "serpapi_api_key": "test-key"} | settings
        return TestClient(server.create_app(Settings(_env_file=None, **options)))

    return run


def test_hotels_are_listed_and_saved(explore):
    far = HOTEL | {"gps_coordinates": {"latitude": 40, "longitude": 3}}
    explorer, google = explore(Google(google_hotels={"properties": [HOTEL, far, {"name": "?"}]}))
    (hotel,) = explorer.hotels(SINGAPORE, IN, OUT, 2)
    assert (hotel.name, hotel.rating, hotel.night_usd, hotel.stars) == ("Owen House", 4.1, 102, 4)
    assert explorer.hotels(SINGAPORE, IN, OUT, 2) == [hotel]
    assert len(google.searches) == 1


def test_prices_are_compared_by_site(explore):
    details = HOTEL | {
        "prices": [price("Agoda", 107), price("Owen House", 132, official=True), {"source": "x"}],
        "featured_prices": [price("agoda", 99)],
        "ratings": [{"stars": 5, "count": 313}],
        "reviews_breakdown": [{"name": "Room", "total_mentioned": 70, "positive": 42}],
    }
    explorer, _ = explore(Google(google_hotels=details))
    hotel = explorer.hotel(TOKEN, SINGAPORE, IN, OUT, 2)
    assert [(o.site, o.total_usd, o.official) for o in hotel.offers] == [
        ("agoda", 198, False),
        ("Owen House", 264, True),
    ]
    assert hotel.rating_counts == {5: 313}
    assert hotel.place_id == "17850127741460836209"


def test_reviews_can_be_searched_and_sorted(explore):
    explorer, google = explore()
    page = explorer.reviews("255", words="wifi", sort="newest")
    assert (page.total, page.topics[0].name, page.next_page) == (527, "wifi", "more")
    review = page.reviews[0]
    assert (review.author, review.photos, review.link) == ("Asha", [PHOTO], "")
    assert google.searches[0]["data_id"] == "0x0:0xff"
    assert google.searches[0]["query"] == "wifi"
    explorer.reviews("255", sort="lowest")
    assert google.searches[1]["sort_by"] == "ratingLow"


def test_top_picks_need_many_good_reviews(explore):
    found = [
        place("Loved by thousands", 4.8, 20000),
        place("Two fans", 5.0, 2),
        place("Good", 4.6, 900),
        place("Also good", 4.5, 800),
        place("Just below", 4.4, 90000),
        place("Unrated", None, None),
    ]
    explorer, _ = explore(Google(google_local={"local_results": found}))
    listed = explorer.places(SINGAPORE, "sights", "")
    assert [each.name for each in listed if each.top_pick] == [
        "Loved by thousands",
        "Good",
        "Also good",
    ]


@pytest.mark.parametrize(
    ("text", "lowest"), [("SGD\xa040–100", 40), ("₹1,200+", 1200), ("$$", None), ("", None)]
)
def test_restaurant_prices_can_be_compared(explore, text, lowest):
    explorer, google = explore(Google(google_local={"local_results": [place("Cafe", price=text)]}))
    (cafe,) = explorer.places(SINGAPORE, "restaurants", "Vegetarian")
    assert cafe.price_from == lowest
    assert google.searches[0]["q"] == "vegetarian restaurants in Singapore, Singapore"


def test_new_searches_have_a_daily_limit(explore):
    explorer, _ = explore(limit=1)
    explorer.places(SINGAPORE, "sights", "")
    with pytest.raises(DataUnavailableError, match="used up"):
        explorer.places(SINGAPORE, "tours", "")
    assert explorer.places(SINGAPORE, "sights", "")  # saved results still work


def test_results_from_an_older_version_are_searched_again(explore, tmp_path):
    explorer, google = explore()
    explorer.places(SINGAPORE, "sights", "")
    (file,) = tmp_path.rglob("*.json")
    file.write_text(file.read_text(encoding="utf-8").replace('"photo"', '"picture"'), "utf-8")
    assert explorer.places(SINGAPORE, "sights", "")[0].photo == PHOTO
    assert len(google.searches) == 2


def test_browsing_needs_a_key(explore):
    explorer, _ = explore(key=None)
    with pytest.raises(DataUnavailableError, match="SerpApi key"):
        explorer.places(SINGAPORE, "sights", "")


def test_only_googles_photos_are_shown():
    assert photo_link(PHOTO) == PHOTO
    for bad in (
        "http://lh3.googleusercontent.com/a",
        "https://evil.com/lh3.googleusercontent.com",
        "https://evilgoogleusercontent.com/a",
        "javascript:alert(1)",
        None,
    ):
        assert photo_link(bad) == ""


@pytest.mark.parametrize("token", ["", "abc", "not a token!", "AAAAAAAAAAAA"])
def test_unknown_tokens_have_no_place_number(token):
    assert place_id_of(token) == ""


def test_cities_are_suggested():
    assert suggest_cities("goa")[0].label == "Goa, IN"
    assert [city.name for city in suggest_cities("bombay")] == ["Mumbai"]
    assert suggest_cities("s") == []
    assert find_to_browse("bali", "ID").name == "Bali"
    assert find_to_browse("Jaipur", "IN").name == "Jaipur"


def test_the_browsing_api(browser):
    page = browser(Google(google_hotels=HOTEL | {"properties": [HOTEL]}))
    assert page.get("/api/cities", params={"q": "singap"}).json()[0]["country"] == "Singapore"
    assert page.get("/api/explore/hotels", params=STAY).json()[0]["name"] == "Owen House"
    assert page.get(f"/api/explore/hotels/{TOKEN}", params=STAY).json()["name"] == "Owen House"
    sights = page.get("/api/explore/sights", params={"city": "Singapore,SG"})
    assert sights.json()[0]["name"] == "Zoo"
    assert page.get("/api/reviews/255").json()["total"] == 527
    assert page.get("/api/rate/USD").json() == {"per_usd": 1.0}
    assert (
        "img-src 'self' https://*.googleusercontent.com"
        in (page.get("/").headers["content-security-policy"])
    )


@pytest.mark.parametrize(
    ("path", "params", "status"),
    [
        ("/api/explore/hotels", STAY | {"check_out": str(IN)}, 422),
        ("/api/explore/hotels", STAY | {"check_in": "2020-01-01"}, 422),
        ("/api/explore/hotels", STAY | {"guests": 50}, 422),
        ("/api/explore/hotels", STAY | {"city": "Nowhere,XX"}, 404),
        ("/api/explore/flights", {"city": "Singapore,SG"}, 422),
        ("/api/reviews/abc", {}, 422),
        ("/api/rate/rupees", {}, 422),
    ],
)
def test_bad_requests_are_refused(browser, path, params, status):
    assert browser().get(path, params=params).status_code == status


def test_without_a_key_the_page_says_so(browser):
    reply = browser(serpapi_api_key=None).get("/api/explore/sights", params={"city": "Goa,IN"})
    assert reply.status_code == 503 and "SerpApi key" in reply.json()["detail"]
