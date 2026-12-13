from datetime import date

import pytest

from wandergraph.grounding import mentions_day, mentions_words, mentions_year

APRIL_10 = date(2027, 4, 10)


@pytest.mark.parametrize(
    "message",
    [
        "flying 10 April",
        "on April 10th",
        "10th of April",
        "April 10-19",
        "10 to 19 April",
        "April 3 to 10",
        "10/04/2027",
        "2027-04-10",
        "the 10th",
        "next Saturday",
        "leaving tomorrow",
    ],
)
def test_stated_days_are_accepted(message):
    assert mentions_day(APRIL_10, message)


@pytest.mark.parametrize("message", ["in April", "10 days in April", "April for 10 people"])
def test_invented_days_are_rejected(message):
    assert not mentions_day(APRIL_10, message)


def test_years():
    assert mentions_year(2027, "April 2027")
    assert mentions_year(2027, "April next year")
    assert not mentions_year(2027, "this December")


def test_words_may_come_from_different_answers():
    message = "Goa under 40k, not 1,500\nbudget_currency: rupees"
    assert mentions_words("40k rupees", message)
    assert not mentions_words("4 rupees", message)
    assert not mentions_words("500 rupees", message)
    assert not mentions_words("90k rupees", message)
