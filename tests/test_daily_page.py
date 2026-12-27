"""The daily forecast page's history: loading, merging, scoring and the run streak.
No network: the published page and the data are stand-ins."""
import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.jobs import daily_page as page

G = ["wind_onshore", "wind_offshore", "solar"]


def _actuals(hours: int) -> pd.DataFrame:
    index = pd.date_range("2026-12-01", periods=hours, freq="h", tz="UTC")
    step = np.arange(hours, dtype=float)
    return pd.DataFrame({"wind_onshore": 10000 + 10 * step, "wind_offshore": 4000 + step,
                         "solar": np.where(step % 24 < 12, 500.0, 0.0)}, index=index)


def _record(origin: pd.Timestamp, issued: str, values: dict) -> dict:
    return {"date": issued[:10], "issued_at": issued, "origin": origin.isoformat(),
            **{t: values[t] for t in G}, "score": None}


def _urlopen_returning(body=None, error=None):
    def fake(url, timeout):
        if error:
            raise error
        return io.BytesIO(json.dumps(body).encode())
    return fake


def test_missing_page_starts_a_new_history_and_other_errors_stop_the_run(monkeypatch):
    not_found = urllib.error.HTTPError("u", 404, "Not Found", {}, None)
    monkeypatch.setattr(page.urllib.request, "urlopen", _urlopen_returning(error=not_found))
    assert page.load_history("u") == {"forecasts": [], "runs": []}
    for error in (urllib.error.HTTPError("u", 503, "Unavailable", {}, None), urllib.error.URLError("timeout")):
        monkeypatch.setattr(page.urllib.request, "urlopen", _urlopen_returning(error=error))
        with pytest.raises(urllib.error.URLError):
            page.load_history("u")
    monkeypatch.setattr(page.urllib.request, "urlopen", _urlopen_returning(body={"forecasts": {}}))
    with pytest.raises(ValueError):
        page.load_history("u")


def test_one_forecast_per_day_and_the_latest_run_wins():
    history = page.empty_history()
    origin = pd.Timestamp("2026-12-03 10:00", tz="UTC")
    page.add_forecast(history, _record(origin, "2026-12-05T06:00", {t: [1.0] for t in G}))
    page.add_forecast(history, _record(origin, "2026-12-04T06:00", {t: [2.0] for t in G}))
    page.add_forecast(history, _record(origin, "2026-12-05T09:00", {t: [3.0] for t in G}))
    assert [(f["date"], f["wind_onshore"]) for f in history["forecasts"]] == [("2026-12-04", [2.0]), ("2026-12-05", [3.0])]


def test_score_uses_only_published_buckets_and_the_backtest_baselines():
    actuals = _actuals(24 * 6)
    origin = actuals.index[48]
    truth = actuals.loc[origin + timedelta(hours=1):origin + timedelta(hours=72)]
    record = _record(origin, "2026-12-03T06:00", {t: list(truth[t] + 100) for t in G})  # always 100 MW too high

    partial = page.score_forecast(record, actuals.loc[:origin + timedelta(hours=30)])
    assert set(partial["buckets"]) == {"1-24"} and partial["complete"] is False
    full = page.score_forecast(record, actuals)
    assert set(full["buckets"]) == {"1-24", "25-72"} and full["complete"] is True
    onshore = full["buckets"]["1-24"]["wind_onshore"]
    assert onshore["model"] == 100.0
    assert onshore["persistence"] == pytest.approx(np.mean(10 * np.arange(1, 25)), abs=0.1)  # flat at the origin value
    assert onshore["seasonal_naive"] == pytest.approx(240.0, abs=0.1)  # the same hour one day earlier


def test_no_score_until_a_whole_bucket_is_published():
    actuals = _actuals(24 * 4)
    origin = actuals.index[-10]
    record = _record(origin, "2026-12-04T06:00", {t: [0.0] * 72 for t in G})
    assert page.score_forecast(record, actuals) is None


def test_summary_averages_scored_forecasts_only():
    scored = {"complete": True, "buckets": {"1-24": {t: {"model": 100.0, "persistence": 300.0, "seasonal_naive": 200.0}
                                                     for t in G}}}
    other = {"complete": True, "buckets": {"1-24": {t: {"model": 50.0, "persistence": 100.0, "seasonal_naive": 100.0}
                                                    for t in G}}}
    summary = page.summarize([{"score": scored}, {"score": other}, {"score": None}])
    assert summary["1-24"]["n"] == 2 and summary["1-24"]["solar"]["model"] == 75.0
    assert "25-72" not in summary


def test_streak_counts_consecutive_days_ending_with_the_latest_run():
    runs = [{"date": d} for d in ["2026-12-01", "2026-12-03", "2026-12-04", "2026-12-05"]]
    assert page.streak(runs) == 3
    history = {"runs": runs}
    page.add_run(history, datetime(2026, 12, 5, 9, tzinfo=timezone.utc), "2026-12-04T00:00:00+00:00")
    assert [r["date"] for r in history["runs"]].count("2026-12-05") == 1
