"""Prices must come from a web page. These tests play an LLM that gets them wrong."""

from decimal import Decimal

import pytest

from wandergraph.live_data import DataUnavailableError
from wandergraph.llm import LLMUnavailableError
from wandergraph.prices import PriceFinder, PriceQuestion, PriceReadings, WebResult
from wandergraph.schemas import LLMUsage

RATES = {"INR": Decimal(100), "SGD": Decimal("1.25"), "USD": Decimal(1)}
ZOO = PriceQuestion(
    label="City Zoo", query="zoo price", city="Manali", official_site="https://www.zoo.example/"
)


def page(snippet, link="https://blog.example/manali-zoo") -> WebResult:
    return WebResult(title="City Zoo", link=link, snippet=snippet)


def reading(amount, quote, currency="INR", result=1, item=1) -> dict:
    return {
        "item": item,
        "result": result,
        "amount": amount,
        "currency": currency,
        "quote": quote,
    }


class Reader:
    def __init__(self, *readings, error=None):
        self.readings, self.error, self.calls = readings, error, 0

    def complete(self, schema, system, user, max_tokens=0):
        self.calls += 1
        if self.error:
            raise self.error
        return PriceReadings(prices=list(self.readings)), LLMUsage(attempts=1)


def rate(currency):
    if currency not in RATES:
        raise DataUnavailableError("no rate")
    return RATES[currency]


def find(pages, *readings, question=ZOO):
    finder = PriceFinder(lambda query: pages, Reader(*readings), rate)
    return finder.find([question])[question.label]


def test_a_price_on_the_page_is_accepted():
    found = find([page("Adults Rs 1,500 each")], reading(1500, "Rs 1,500"))
    assert found.best.usd == Decimal("15.00")
    assert found.best.link == "https://blog.example/manali-zoo"
    assert not found.best.official


@pytest.mark.parametrize(
    ("snippet", "wrong"),
    [
        ("Adults Rs 50", reading(40, "Rs 40")),  # not on the page
        ("Adults Rs 50", reading(40, "Rs 50")),  # the quote says something else
        ("Adults Rs 500", reading(50, "Rs 500")),  # only part of the number
        ("Adults Rs 50", reading(50, "Rs 50", "USD")),  # wrong currency
        ("Adults 50", reading(50, "Adults 50")),  # the page gives no currency
        ("Adults Rs 50", reading(0, "Rs 50")),  # free, but the page doesn't say so
        ("Adults Rs 50", reading(50, "Rs 50", result=2)),  # no such page
        ("Adults Rs 50", reading(-50, "Rs 50")),
        ("Adults XYZ 50", reading(50, "XYZ 50", "XYZ")),
    ],
)
def test_prices_the_page_does_not_state_are_dropped(snippet, wrong):
    assert find([page(snippet)], wrong).best is None


def test_pages_about_another_city_are_dropped():
    """A real run priced a park in Manali from the site of a park in Bhopal."""
    other = page("Adults Rs 50", "https://cityzoo.org/bhopal")
    assert find([other], reading(50, "Rs 50")).best is None


def test_social_media_is_not_a_source():
    post = page("Manali zoo Rs 50", "https://www.instagram.com/reel/1")
    assert find([post], reading(50, "Rs 50")).best is None


def test_an_official_price_comes_first():
    pages = [
        page("Rs 90"),
        page("Rs 70", "https://tickets.zoo.example/"),
        page("Rs 80", "https://manali.gov.in/zoo"),
    ]
    readings = [reading(90, "Rs 90"), reading(70, "Rs 70", result=2)]
    found = find(pages, *readings, reading(80, "Rs 80", result=3))
    assert [source.official for source in found.sources] == [True, True, False]
    assert found.best.amount == 70


def test_the_higher_of_two_unofficial_prices_is_used():
    pages = [page("Rs 5"), page("Rs 50", "https://other.example/manali")]
    assert find(pages, reading(5, "Rs 5"), reading(50, "Rs 50", result=2)).best.amount == 50


def test_free_entry_and_bare_dollar_signs():
    assert find([page("Entry is free")], reading(0, "Entry is free")).best.usd == 0
    assert find([page("Adult. $25")], reading(25, "$25", "SGD")).best.usd == Decimal("20.00")


def test_answers_are_reused_but_failures_are_tried_again():
    reader = Reader(reading(50, "Rs 50"))
    finder = PriceFinder(lambda query: [page("Rs 50")], reader, rate)
    finder.find([ZOO])
    finder.find([ZOO])
    assert reader.calls == 1

    reader = Reader(reading(50, "Rs 50"), error=LLMUnavailableError("busy"))
    finder = PriceFinder(lambda query: [page("Rs 50")], reader, rate)
    assert finder.find([ZOO])["City Zoo"].best is None
    reader.error = None
    assert finder.find([ZOO])["City Zoo"].best.amount == 50


def test_a_failed_search_leaves_the_item_unpriced():
    def search(query):
        raise DataUnavailableError("down")

    reader = Reader()
    assert PriceFinder(search, reader, rate).find([ZOO])["City Zoo"].best is None
    assert reader.calls == 0
