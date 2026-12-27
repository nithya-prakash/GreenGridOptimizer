"""Chronos-2 / Holt-Winters comparison: same runs as the backtest, no future data, same error formula.
No model is downloaded: Chronos is replaced by a fake pipeline that records its inputs."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtest import baseline_forecasts, horizon_errors, lead_matched_weather
from src.evaluation.foundation import (WEATHER, backtest_runs, check_same_runs, chronos_forecasts,
                                       holt_winters_forecast, summarize)
from src.features.feature_engineering import GENERATION_COLUMNS
from tests.conftest import synthetic_raw

H = 72


def previous_runs_for(raw: pd.DataFrame) -> pd.DataFrame:
    """Lead-day forecasts tagged with their issue day, so we can see which one was used."""
    return pd.concat([pd.DataFrame(float(d), index=raw.index, columns=[f"{c}__d{d}" for c in WEATHER])
                      for d in (1, 2, 3)], axis=1)


def stored_for(raw: pd.DataFrame, test_size: int = 168, n_folds: int = 2, step: int = 7) -> dict:
    """Like the real backtest: the last test hour is one hour before the data ends."""
    end = len(raw) - 1
    folds = []
    for f in range(n_folds):
        start = end - (n_folds - f) * test_size
        folds.append({"fold": f, "test_start": str(raw.index[start]), "test_end": str(raw.index[start + test_size - 1])})
    return {"folds": folds, "origin_step_hours": step, "horizon_hours": H}


class FakeChronos:
    """Stands in for Chronos2Pipeline.predict_df: records the inputs, predicts -5 then 7 (to test clipping)."""

    def __init__(self):
        self.calls = []

    def predict_df(self, df, future_df=None, prediction_length=None, **kwargs):
        self.calls.append((df, future_df, prediction_length))
        rows = []
        for item, g in df.groupby("item_id", sort=False):
            last = g["timestamp"].max()
            ts = pd.date_range(last + pd.Timedelta(hours=1), periods=prediction_length, freq="h")
            rows.append(pd.DataFrame({"item_id": item, "timestamp": ts, "target_name": "target",
                                      "predictions": [-5.0] + [7.0] * (prediction_length - 1)}))
        return pd.concat(rows, ignore_index=True)


def test_holt_winters_continues_a_clean_daily_cycle_and_never_goes_negative():
    hours = np.arange(24 * 20 + H)
    series = 1000 + 500 * np.sin(2 * np.pi * hours / 24)
    history = pd.Series(series[:-H], index=pd.date_range("2026-08-01", periods=len(hours) - H, freq="h"))
    forecast = holt_winters_forecast(history, H)
    assert forecast.shape == (H,) and np.isfinite(forecast).all()
    assert np.abs(forecast - series[-H:]).max() < 10  # 1% of the cycle's amplitude
    assert (holt_winters_forecast(history - 1500, H) >= 0).all()


def test_runs_come_from_the_stored_test_windows_and_a_wrong_window_is_refused():
    raw = synthetic_raw(600)
    stored = stored_for(raw)
    runs = backtest_runs(stored, raw.index, None, test_size=168)
    first = pd.Timestamp(stored["folds"][0]["test_start"])
    assert runs[0] == (0, first) and runs[1] == (0, first + pd.Timedelta(hours=7))
    # every 7h through the week; the last week keeps only runs with 72h of actuals left (as in the real backtest)
    assert [f for f, _ in runs].count(0) == 24 and [f for f, _ in runs].count(1) == 14
    assert max(o for _, o in runs) + pd.Timedelta(hours=H) <= raw.index[-1]
    with pytest.raises(ValueError, match="test hours"):
        backtest_runs(stored, raw.index, None, test_size=24)


def test_a_split_shifted_by_one_hour_fails_the_persistence_check():
    raw = synthetic_raw(600)
    stored = stored_for(raw)
    runs = backtest_runs(stored, raw.index, None, test_size=168)
    errs = []
    for fold, origin in runs:
        e = horizon_errors(baseline_forecasts(raw, origin, H)["persistence"], raw, origin)
        e["fold"] = fold
        errs.append(e)
    ours = summarize(pd.concat(errs), H)
    stored["folds"][0]["recursive_origins"], stored["folds"][1]["recursive_origins"] = 24, 14
    stored["targets"] = {t: {"recursive_mae_by_horizon": {b: {"persistence_MAE": v["MAE_mean"]} for b, v in ours[t].items()}}
                         for t in GENERATION_COLUMNS}
    check_same_runs(runs, raw, stored, H)  # the true runs pass
    shifted = [(f, o + pd.Timedelta(hours=1)) for f, o in runs]
    with pytest.raises(ValueError, match="persistence MAE differs"):
        check_same_runs(shifted, raw, stored, H)


def test_chronos_sees_only_history_and_the_weather_forecast_issued_at_the_origin():
    raw = synthetic_raw(400)
    prev = previous_runs_for(raw)
    origins = [raw.index[200], raw.index[207]]
    fake = FakeChronos()
    out = chronos_forecasts(fake, [(0, o) for o in origins], raw, prev, H, with_weather=True)

    context, future, length = fake.calls[0]
    assert length == H and len(context["item_id"].unique()) == len(origins) * len(GENERATION_COLUMNS)
    for origin in origins:
        for target in GENERATION_COLUMNS:
            item = f"{origin.isoformat()}|{target}"
            c, f = context[context.item_id == item], future[future.item_id == item]
            assert c["timestamp"].max() == origin.tz_convert(None)  # nothing after the origin (UTC, no time zone)
            assert np.allclose(c["target"].to_numpy(), raw.loc[:origin, target].to_numpy())
            expected = lead_matched_weather(raw, prev, origin, H)
            assert (f["timestamp"].to_numpy() == expected.index.tz_convert(None).to_numpy()).all()
            assert np.allclose(f[WEATHER].to_numpy(), expected[WEATHER].to_numpy())
        frame = out[origin]
        assert list(frame.columns) == GENERATION_COLUMNS and frame.index[0] == origin + pd.Timedelta(hours=1)
        assert frame.iloc[0].eq(0).all() and frame.iloc[1:].eq(7).all().all()  # -5 clipped to 0


def test_chronos_without_weather_gets_no_covariates():
    raw = synthetic_raw(400)
    fake = FakeChronos()
    chronos_forecasts(fake, [(0, raw.index[200])], raw, previous_runs_for(raw), H, with_weather=False)
    context, future, _ = fake.calls[0]
    assert future is None and set(context.columns) == {"item_id", "timestamp", "target"}


def test_summary_uses_the_backtest_formula():
    errors = pd.DataFrame({t: [1.0, 3.0, 10.0, 30.0] for t in GENERATION_COLUMNS}, index=[1, 1, 1, 1])
    errors["fold"] = [0, 0, 1, 1]
    s = summarize(errors, H)["solar"]["1h"]
    assert s["MAE_mean"] == 11.0 and s["n_errors"] == 4
    assert s["MAE_std_across_folds"] == pytest.approx(np.std([2.0, 20.0]))  # ddof=0 over per-fold means
