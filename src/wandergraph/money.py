"""Turn phrases like "1.5 lakh rupees" into exact amounts, in code rather than by LLM."""

import re
from decimal import Decimal

from pydantic import BaseModel, Field

_CURRENCY_PATTERNS = {
    "INR": r"₹|\brs\b|\binr\b|\brupees?\b",
    "USD": r"(?<![a-z])(?:us)?\$|\busd\b|\bdollars?\b",  # a bare "$" is read as US dollars
    "EUR": r"€|\beur\b|\beuros?\b",
    "GBP": r"£|\bgbp\b|\bpounds?\b",
    "JPY": r"¥|\bjpy\b|\byen\b",
    "AED": r"\baed\b|\bdirhams?\b",
    "SGD": r"\bs\$|\bsgd\b",
    "AUD": r"\ba\$|\baud\b",
    "CAD": r"\bc\$|\bcad\b",
    "THB": r"฿|\bthb\b|\bbaht\b",
    "BDT": r"৳|\bbdt\b|\btaka\b",
}

_MULTIPLIERS = {
    "k": 1_000,
    "thousand": 1_000,
    "l": 100_000,
    "lac": 100_000,
    "lakh": 100_000,
    "m": 1_000_000,
    "million": 1_000_000,
    "cr": 10_000_000,
    "crore": 10_000_000,
}

_AMOUNT = re.compile(
    r"(?<!\d)(?<!\d[.,])(\d[\d,]*(?:\.\d+)?)\s*(?:(k|thousand|l|lac|lakh|m|million|cr|crore)s?\b)?"
)


class Money(BaseModel):
    amount: Decimal = Field(gt=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")


def find_currencies(text: str) -> set[str]:
    """Return every currency mentioned in the text, as ISO codes."""
    # "Rs.50,000" and "INR50000" have no word boundary before the digits, so add one.
    spaced = re.sub(r"([a-z])\.?(?=\d)", r"\1 ", text.lower())
    spaced = re.sub(r"(?<=\d)(?=[a-z])", " ", spaced)
    return {code for code, pattern in _CURRENCY_PATTERNS.items() if re.search(pattern, spaced)}


def parse_amount(text: str) -> Decimal | None:
    """Return the amount in the text, or None if there isn't a clear one.

    For a range such as "1 to 1.5 lakh" this is the upper end, since a budget is a limit.
    """
    amounts = []
    for number, unit in _AMOUNT.findall(text.lower()):
        value = _parse_number(number, has_unit=bool(unit))
        if value is None:
            return None
        amounts.append(value * _MULTIPLIERS.get(unit, 1))
    largest = max(amounts, default=Decimal(0))
    return largest if largest > 0 else None


def _parse_number(number: str, has_unit: bool) -> Decimal | None:
    number = number.rstrip(",")
    # A comma must be a thousands separator. "1,5" could mean 1.5, so don't guess.
    if "," in number and len(number.split(".")[0].split(",")[-1]) != 3:
        return None
    # Prices don't have three decimals, so "1.200" is the European way to write 1200.
    if not has_unit and re.fullmatch(r"\d{1,3}\.\d{3}", number):
        number = number.replace(".", "")
    return Decimal(number.replace(",", ""))
