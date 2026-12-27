"""
Builds the daily forecast page (site/, published by .github/workflows/daily-page.yml).

Each run refreshes the data and trains (src/jobs/refresh.py), forecasts 72 h with the
function the API serves (src/models/serving.py), adds the forecast to the page's
history, and scores every stored forecast whose hours SMARD has since published,
against the backtest's persistence and seasonal-naive baselines.

The history lives in the published page (history.json), not in git, so the daily run
commits nothing. A missing page (HTTP 404, the first run) starts a new history; any other
failure to read it stops the run before anything is built, so a network problem can
never replace the history with an empty one.

    python -m src.jobs.daily_page                 # what the workflow runs
    python -m src.jobs.daily_page --skip-refresh  # reuse the current data and models
"""
import argparse
import json
import shutil
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import joblib
import pandas as pd

from src.evaluation.backtest import baseline_forecasts
from src.evaluation.intervals import halfwidth_for_lead
from src.features.feature_engineering import GENERATION_COLUMNS
from src.models.serving import forecast_from_dataset
from src.utils.config import settings
from src.utils.logger import log

HISTORY_URL = "https://nithya-prakash.github.io/GreenGridOptimizer/history.json"
TEMPLATE = settings.BASE_DIR / "docs" / "daily" / "index.html"
SITE = settings.BASE_DIR / "site"
BUCKETS = [(1, 24), (25, 72)]
METHODS = ["model", "persistence", "seasonal_naive"]
KEEP_FORECASTS = 400
RECENT_HOURS = 7 * 24


def empty_history() -> dict:
    return {"forecasts": [], "runs": []}


def load_history(url: str) -> dict:
    """The published history; a new one only if the page doesn't exist yet (404)."""
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            history = json.load(response)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            log.info("No published history yet; starting a new one.")
            return empty_history()
        raise
    if not isinstance(history.get("forecasts"), list) or not isinstance(history.get("runs"), list):
        raise ValueError("The published history.json has an unexpected shape")
    return history


def forecast_record(forecast: pd.DataFrame, issued_at: datetime) -> dict:
    origin = forecast.index[0] - timedelta(hours=1)
    return {
        "date": issued_at.date().isoformat(),
        "issued_at": issued_at.isoformat(timespec="minutes"),
        "origin": origin.isoformat(),
        **{t: [round(float(v), 1) for v in forecast[t]] for t in GENERATION_COLUMNS},
        "score": None,
    }


def add_forecast(history: dict, record: dict) -> None:
    """One forecast per day: a second run on the same day replaces that day's forecast."""
    kept = [f for f in history["forecasts"] if f["date"] != record["date"]]
    history["forecasts"] = sorted(kept + [record], key=lambda f: f["date"])[-KEEP_FORECASTS:]


def _hours(record: dict) -> pd.DatetimeIndex:
    origin = pd.Timestamp(record["origin"])
    return pd.date_range(origin + timedelta(hours=1), periods=len(record[GENERATION_COLUMNS[0]]), freq="h")


def score_forecast(record: dict, actuals: pd.DataFrame) -> Optional[dict]:
    """Mean absolute error (MW) per lead bucket, for the model and both baselines, over
    the buckets whose every hour now has published generation. None if no bucket does."""
    index = _hours(record)
    published = actuals.dropna(subset=GENERATION_COLUMNS).index
    try:
        baselines = baseline_forecasts(actuals, pd.Timestamp(record["origin"]), len(index))
    except KeyError:  # the origin or the day before it is missing from the data
        return None
    forecast = pd.DataFrame({t: record[t] for t in GENERATION_COLUMNS}, index=index)
    buckets = {}
    for lo, hi in BUCKETS:
        hours = index[lo - 1:hi]
        if len(hours) < hi - lo + 1 or not hours.isin(published).all():
            continue
        actual = actuals.loc[hours, GENERATION_COLUMNS]
        predictions = {"model": forecast, **baselines}
        buckets[f"{lo}-{hi}"] = {
            t: {m: round(float((predictions[m].loc[hours, t] - actual[t]).abs().mean()), 1) for m in METHODS}
            for t in GENERATION_COLUMNS
        }
    if not buckets:
        return None
    return {"complete": bool(index.isin(published).all()), "buckets": buckets}


def summarize(forecasts: list) -> dict:
    """Average of the per-forecast errors, per bucket, target and method."""
    summary = {}
    for lo, hi in BUCKETS:
        key = f"{lo}-{hi}"
        scored = [f["score"]["buckets"][key] for f in forecasts if f.get("score") and key in f["score"]["buckets"]]
        if scored:
            summary[key] = {
                "n": len(scored),
                **{t: {m: round(sum(s[t][m] for s in scored) / len(scored), 1) for m in METHODS}
                   for t in GENERATION_COLUMNS},
            }
    return summary


def add_run(history: dict, issued_at: datetime, origin: str) -> None:
    runs = [r for r in history["runs"] if r["date"] != issued_at.date().isoformat()]
    runs.append({"date": issued_at.date().isoformat(), "issued_at": issued_at.isoformat(timespec="minutes"),
                 "origin": origin})
    history["runs"] = sorted(runs, key=lambda r: r["date"])


def streak(runs: list) -> int:
    """Consecutive days with a run, ending with the latest run."""
    days = sorted({date.fromisoformat(r["date"]) for r in runs}, reverse=True)
    count = 0
    for expected, day in zip((days[0] - timedelta(days=i) for i in range(len(days))), days):
        if day != expected:
            break
        count += 1
    return count


def _series(frame: pd.DataFrame) -> dict:
    return {"start": frame.index[0].isoformat(),
            **{t: [None if pd.isna(v) else round(float(v), 1) for v in frame[t]] for t in GENERATION_COLUMNS}}


def interval_halfwidths(horizon: int) -> Optional[dict]:
    """The backtest's conformal half-widths per lead, as the API serves them."""
    try:
        intervals = json.loads((settings.MODELS_DIR / "forecast_intervals.json").read_text())
    except (OSError, ValueError):
        return None
    return {"confidence": 1 - intervals["alpha"],
            **{t: [halfwidth_for_lead(intervals, t, lead) for lead in range(1, horizon + 1)]
               for t in GENERATION_COLUMNS}}


def load_models() -> tuple:
    folder = settings.PRODUCTION_MODEL_DIR
    models = {t: joblib.load(folder / f"model_{t}.pkl") for t in GENERATION_COLUMNS}
    return models, joblib.load(folder / "model_solar_direct.pkl")


def build(history: dict, issued_at: datetime) -> dict:
    master = settings.PROCESSED_DATA_DIR / "master_dataset.parquet"
    models, solar_direct = load_models()
    forecast = forecast_from_dataset(models, solar_direct, master)
    record = forecast_record(forecast, issued_at)
    add_forecast(history, record)

    actuals = pd.read_parquet(master)[GENERATION_COLUMNS]
    actuals.index = pd.to_datetime(actuals.index)
    for f in history["forecasts"]:
        if not (f.get("score") or {}).get("complete"):
            f["score"] = score_forecast(f, actuals)

    add_run(history, issued_at, record["origin"])
    history.update(
        updated_at=issued_at.isoformat(timespec="minutes"),
        data_through=record["origin"],
        streak_days=streak(history["runs"]),
        summary=summarize(history["forecasts"]),
        recent_actuals=_series(actuals.dropna(subset=GENERATION_COLUMNS).tail(RECENT_HOURS)),
        intervals=interval_halfwidths(len(forecast)),
    )
    return history


def write_site(history: dict) -> None:
    SITE.mkdir(exist_ok=True)
    tmp = SITE / "history.json.tmp"
    tmp.write_text(json.dumps(history, separators=(",", ":")))
    tmp.replace(SITE / "history.json")
    shutil.copyfile(TEMPLATE, SITE / "index.html")


def main(args: argparse.Namespace) -> None:
    history = load_history(args.history_url)  # first: a failed read stops before any work
    if not args.skip_refresh:
        from src.jobs.refresh import refresh_once
        if not refresh_once():
            raise SystemExit("Refresh failed; the published page stays as it is.")
    history = build(history, datetime.now(timezone.utc))
    write_site(history)
    log.info(f"Daily page: {len(history['forecasts'])} forecasts, {history['streak_days']} day(s) in a row, "
             f"data through {history['data_through']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--history-url", default=HISTORY_URL)
    parser.add_argument("--skip-refresh", action="store_true")
    main(parser.parse_args())
