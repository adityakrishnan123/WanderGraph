"""Free live data: past weather from Open-Meteo and exchange rates from ExchangeRate-API."""

import time
from calendar import monthrange
from datetime import date
from decimal import Decimal
from statistics import mean

import httpx
from pydantic import BaseModel

from wandergraph.places import City

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
RATES_URL = "https://open.er-api.com/v6/latest/USD"
ATTEMPTS = 3
RAINY_DAY_MM = 1.0


class DataUnavailableError(Exception):
    """A data source failed, even after retries."""


class Weather(BaseModel):
    city: str
    based_on: str
    average_high_c: float
    average_low_c: float
    rainy_days: int


def new_client() -> httpx.Client:
    return httpx.Client(timeout=15, headers={"User-Agent": "WanderGraph/0.1"})


def typical_weather(city: City, month: int, today: date, client: httpx.Client) -> Weather:
    """Summarise the same month in the most recent year with complete data.

    Forecasts only reach about two weeks ahead, and most trips are planned earlier than that.
    """
    year = today.year if month < today.month - 1 else today.year - 1
    data = get_json(
        client,
        WEATHER_URL,
        {
            "latitude": city.latitude,
            "longitude": city.longitude,
            "start_date": f"{year}-{month:02d}-01",
            "end_date": f"{year}-{month:02d}-{monthrange(year, month)[1]}",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto",
        },
    )
    try:
        highs, lows, rain = (
            [value for value in data["daily"][key] if value is not None]
            for key in ("temperature_2m_max", "temperature_2m_min", "precipitation_sum")
        )
        return Weather(
            city=city.label,
            based_on=f"{year}-{month:02d}",
            average_high_c=round(mean(highs), 1),
            average_low_c=round(mean(lows), 1),
            rainy_days=sum(amount >= RAINY_DAY_MM for amount in rain),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise DataUnavailableError("The weather service sent unexpected data.") from error


def units_per_usd(currency: str, client: httpx.Client) -> Decimal:
    if currency == "USD":
        return Decimal(1)
    data = get_json(client, RATES_URL, {})
    try:
        return Decimal(str(data["rates"][currency]))
    except (KeyError, TypeError) as error:
        raise DataUnavailableError(f"No exchange rate for {currency}.") from error


def get_json(client: httpx.Client, url: str, params: dict, timeout: float = 15) -> dict:
    """GET with retries for temporary problems only. A bad request won't fix itself."""
    host = httpx.URL(url).host
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = client.get(url, params=params, timeout=timeout)
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                return response.json()
        except httpx.TransportError:
            pass
        except (httpx.HTTPStatusError, ValueError) as error:
            raise DataUnavailableError(f"{host} rejected the request.") from error
        if attempt < ATTEMPTS:
            time.sleep(0.5 * 2 ** (attempt - 1))
    raise DataUnavailableError(f"{host} is not responding.")
