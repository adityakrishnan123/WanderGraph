from decimal import Decimal

import pytest

from wandergraph.money import find_currencies, parse_amount


@pytest.mark.parametrize(
    ("text", "amount"),
    [
        ("₹1.5 lakh", 150_000),
        ("2 lakhs", 200_000),
        ("1.5L", 150_000),
        ("₹1,50,000", 150_000),
        ("$1,200", 1_200),
        ("50k INR", 50_000),
        ("Rs.50,000", 50_000),
        ("1 crore", 10_000_000),
        ("99.50 EUR", "99.50"),
        ("1.200 €", 1_200),
        ("1 to 1.5 lakh", 150_000),
        ("between 1000 and 1500 USD", 1_500),
    ],
)
def test_parse_amount(text, amount):
    assert parse_amount(text) == Decimal(str(amount))


@pytest.mark.parametrize("text", ["", "cheap", "two lakh", "1,5 lakh", "0 USD"])
def test_unclear_amounts_are_not_guessed(text):
    assert parse_amount(text) is None


@pytest.mark.parametrize(
    ("text", "currencies"),
    [
        ("₹1.5 lakh", {"INR"}),
        ("Rs.50,000", {"INR"}),
        ("INR50000", {"INR"}),
        ("50000rs", {"INR"}),
        ("$1200", {"USD"}),
        ("US$1200", {"USD"}),
        ("S$900", {"SGD"}),
        ("A$900", {"AUD"}),
        ("2 lakhs", set()),
        ("500 USD or 40000 rupees", {"USD", "INR"}),
    ],
)
def test_find_currencies(text, currencies):
    assert find_currencies(text) == currencies
