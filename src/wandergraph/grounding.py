"""Check that facts returned by the LLM are really in the user's message.

Models fill gaps with plausible inventions, such as 1 May when the user only said "in May".
"""

import re
import unicodedata
from datetime import date

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")

# Phrases that point to a specific day without giving its number.
_RELATIVE_DAY = re.compile(
    r"\b(today|tonight|tomorrow|weekend|(mon|tues|wednes|thurs|fri|satur|sun)day"
    r"|next week|in (a|an|\w+) (days?|weeks?)|days? from now|weeks? from now"
    r"|christmas|new year'?s?)\b"
)


def mentions(phrase: str, message: str) -> bool:
    """True if the phrase is in the message, ignoring case, accents and spacing."""
    phrase = normalize(phrase)
    return bool(phrase) and phrase in normalize(message)


def mentions_words(phrase: str, message: str) -> bool:
    """True if the phrase, or each of its words, is in the message. "5" is not in "500"."""
    if mentions(phrase, message):
        return True
    words, text = normalize(phrase).split(), normalize(message)
    return bool(words) and all(
        re.search(rf"(?<![\w.,]){re.escape(word)}(?!\w|[.,]\d)", text) for word in words
    )


def mentions_day(day: date, message: str, relative: bool = True) -> bool:
    """True if the message gives a specific day that could be this one.

    Words like "tomorrow" can't be matched to a date here, so they allow any day unless
    relative is False.
    """
    text = normalize(message)
    if relative and _RELATIVE_DAY.search(text):
        return True

    number = rf"(?<!\d)0?{day.day}(?:st|nd|rd|th)?(?!\d)"
    any_number = r"\d{1,2}(?:st|nd|rd|th)?"
    month = rf"{_MONTHS[day.month - 1]}[a-z]*\.?"
    to = r"\s*(?:-|–|to|till|until)\s*"
    patterns = (
        rf"{number}\s*(?:of\s+)?{month}",  # 10 April, 10th of April
        rf"{month}\s*{number}",  # April 10
        rf"{number}{to}{any_number}\s*(?:of\s+)?{month}",  # 10 to 19 April, for the 10th
        rf"{month}\s*{any_number}{to}{number}",  # April 10-19, for the 19th
        rf"(?<!\d)0?{day.day}(?:st|nd|rd|th)\b",  # the 10th
        rf"(?<!\d)0?{day.day}[/.-]0?{day.month}(?!\d)",  # 10/04
        rf"(?<!\d)0?{day.month}[/.-]0?{day.day}(?!\d)",  # 04/10, 2027-04-10
    )
    return any(re.search(pattern, text) for pattern in patterns)


def mentions_year(year: int, message: str) -> bool:
    text = normalize(message)
    return str(year) in text or f"'{year % 100:02d}" in text or "next year" in text


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).split())
