"""
The served multi-step forecast, built from the processed dataset: shared by the
/forecast endpoint and the daily forecast page (src/jobs/daily_page.py), so both
show exactly the same numbers.
"""
from datetime import timedelta
from typing import Any, Dict

import pandas as pd

from src.features.feature_engineering import GENERATION_COLUMNS
from src.ingestion.weather_client import WeatherClient
from src.models.recursive import GAP_FLAG_COLUMNS, recursive_forecast
from src.utils.config import settings


class ForecastUnavailable(Exception):
    """The forecast can't be built from the current data (the API answers 503)."""


def forecast_from_dataset(models: Dict[str, Any], solar_direct: Any, master_path) -> pd.DataFrame:
    """72h (MAX_FORECAST_HOURS_AHEAD) forecast from the last hour with generation data,
    using live Open-Meteo forecast weather for every future hour."""
    df = pd.read_parquet(master_path)
    raw_cols = [c for c in GENERATION_COLUMNS + WeatherClient.WEATHER_COLUMNS + GAP_FLAG_COLUMNS if c in df.columns]
    history = df[raw_cols].dropna(subset=GENERATION_COLUMNS).tail(settings.FORECAST_HISTORY_HOURS).copy()
    history.index = pd.to_datetime(history.index)
    if history.empty:
        raise ForecastUnavailable("Not enough historical data to build a forecast")

    horizon = settings.MAX_FORECAST_HOURS_AHEAD
    last_known_ts = history.index.max()

    # Every step needs the forecast weather for the hour it predicts (the *_next_1h features).
    forecast_start = last_known_ts + timedelta(hours=1)
    forecast_end = last_known_ts + timedelta(hours=horizon)
    weather_future = WeatherClient().fetch_forecast(forecast_start.date(), forecast_end.date())
    if weather_future is None or weather_future.empty:
        raise ForecastUnavailable("Could not fetch weather forecast from Open-Meteo")

    expected_hours = pd.date_range(forecast_start, forecast_end, freq="h", tz="UTC")
    missing = expected_hours.difference(weather_future.dropna().index)
    if len(missing) > 0:
        raise ForecastUnavailable(
            f"Weather forecast does not cover the forecast window ({len(missing)} hour(s) missing). "
            "Historical data may be stale — check the refresh job."
        )
    return recursive_forecast(models, history, weather_future, horizon, solar_direct_model=solar_direct)
