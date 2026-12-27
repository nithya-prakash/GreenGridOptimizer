"""
Zero-shot Chronos-2 and a Holt-Winters baseline on the walk-forward backtest's exact forecast runs.

The runs (fold, origin) come from the same code as src/evaluation/backtest.py, and before
anything is reported the persistence baseline is recomputed from them and must match the
stored backtest to the last digit. XGBoost's numbers are read from models/backtest_results.json;
it is not re-trained here.

Models, each forecasting 72 hours from every origin:
- chronos2:          Chronos-2 (amazon/chronos-2), zero-shot, the target's own history only.
- chronos2_weather:  the same model, plus the 13 weather columns as covariates: their history,
                     and for the future hours the lead-matched forecasts XGBoost also gets.
- holt_winters:      statsmodels additive Holt-Winters, 24h season, refit at every origin.
Negative forecasts are clipped to 0 for all three (generation cannot be negative).

    python -m src.evaluation.foundation               # about 5 min on a laptop CPU
    python -m src.evaluation.foundation --device mps  # Apple GPU
Chronos needs the optional requirements-foundation.txt (torch + chronos-forecasting).
"""

# torch must load before xgboost (imported by backtest.py): on macOS, XGBoost's and torch's
# OpenMP runtimes crash the process (segfault) when loaded in the other order.
try:
    import torch  # noqa: F401
except ImportError:  # Holt-Winters only (--skip-chronos), e.g. in the Docker image
    pass

import argparse
import json
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd

from src.evaluation.backtest import (HORIZON_BUCKETS, _bucket_label, _fold_origins,
                                     baseline_forecasts, horizon_errors, lead_matched_weather)
from src.features.feature_engineering import GENERATION_COLUMNS
from src.ingestion.weather_client import WeatherClient
from src.utils.config import settings
from src.utils.logger import log

CHRONOS_MODEL = "amazon/chronos-2"
WEATHER = WeatherClient.WEATHER_COLUMNS


def backtest_runs(stored: dict, features_index: pd.DatetimeIndex, previous_runs: pd.DataFrame | None,
                  test_size: int) -> list[tuple[int, pd.Timestamp]]:
    """Every (fold, origin) the stored backtest evaluated, in the same order.

    The test windows come from the stored fold records, not from today's row count: the data
    may have been refreshed since (one more hour shifts every origin). The data end is the hour
    after the last test row, as it was when the backtest ran."""
    step, horizon = stored["origin_step_hours"], stored["horizon_hours"]
    raw_end = pd.Timestamp(stored["folds"][-1]["test_end"]) + timedelta(hours=1)
    runs = []
    for meta in stored["folds"]:
        test_index = features_index[(features_index >= pd.Timestamp(meta["test_start"]))
                                    & (features_index <= pd.Timestamp(meta["test_end"]))]
        if len(test_index) != test_size:
            raise ValueError(f"fold {meta['fold']}: {len(test_index)} test hours in the data, expected {test_size}")
        runs += [(meta["fold"], o) for o in _fold_origins(test_index, raw_end, previous_runs, step, horizon)]
    return runs


def holt_winters_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Additive Holt-Winters with a 24h season, fitted on all history up to the origin."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence warnings on flat night-time solar
        fit = ExponentialSmoothing(history.to_numpy(dtype=float), trend=None, seasonal="add",
                                   seasonal_periods=24, initialization_method="estimated").fit()
    return np.clip(fit.forecast(horizon), 0, None)


def load_chronos(device: str = "cpu"):
    from chronos import Chronos2Pipeline  # optional dependency: requirements-foundation.txt

    return Chronos2Pipeline.from_pretrained(CHRONOS_MODEL, device_map=device)


def _naive_utc(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Chronos wants plain datetime64 time stamps; the data is UTC."""
    return index.tz_convert(None) if index.tz is not None else index


def chronos_forecasts(pipeline, runs: list[tuple[int, pd.Timestamp]], raw: pd.DataFrame,
                      previous_runs: pd.DataFrame | None, horizon: int, with_weather: bool) -> dict:
    """One forecast frame (index = the horizon's hours, columns = targets) per origin.

    The context for an origin is every row up to and including the origin; nothing after it.
    With weather, past covariates are the archived weather in the context and the future
    covariates are lead_matched_weather(), i.e. what was forecast at the origin."""
    context, future = [], []
    for _, origin in runs:
        hist = raw.loc[:origin]
        fut_index = pd.date_range(origin + timedelta(hours=1), periods=horizon, freq="h")
        fut_weather = (lead_matched_weather(raw, previous_runs, origin, horizon) if previous_runs is not None
                       else raw.loc[fut_index, WEATHER])
        for target in GENERATION_COLUMNS:
            item = f"{origin.isoformat()}|{target}"
            c = pd.DataFrame({"item_id": item, "timestamp": _naive_utc(hist.index), "target": hist[target].to_numpy()})
            if with_weather:
                c[WEATHER] = hist[WEATHER].to_numpy()
                f = pd.DataFrame({"item_id": item, "timestamp": _naive_utc(fut_index)})
                f[WEATHER] = fut_weather[WEATHER].to_numpy()
                future.append(f)
            context.append(c)
    pred = pipeline.predict_df(pd.concat(context, ignore_index=True),
                               future_df=pd.concat(future, ignore_index=True) if with_weather else None,
                               prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9], freq="h")
    out = {}
    for item, g in pred.groupby("item_id", sort=False):
        origin_s, target = item.split("|")
        origin = pd.Timestamp(origin_s)
        frame = out.setdefault(origin, pd.DataFrame(index=pd.date_range(origin + timedelta(hours=1),
                                                                        periods=horizon, freq="h")))
        frame[target] = np.clip(g.sort_values("timestamp")["predictions"].to_numpy(dtype=float), 0, None)
    return out


def summarize(errors: pd.DataFrame, horizon: int) -> dict:
    """MAE per lead bucket and target, computed exactly like the backtest's table: mean over
    all errors in the bucket, spread = std (ddof=0) of the per-fold means."""
    out = {}
    for target in GENERATION_COLUMNS:
        out[target] = {}
        for lo, hi in HORIZON_BUCKETS:
            if lo > horizon:
                continue
            b = errors[(errors.index >= lo) & (errors.index <= min(hi, horizon))]
            out[target][_bucket_label(lo, min(hi, horizon))] = {
                "MAE_mean": float(b[target].mean()),
                "MAE_std_across_folds": float(b.groupby("fold")[target].mean().std(ddof=0)),
                "n_errors": int(len(b)),
            }
    return out


def check_same_runs(runs, raw: pd.DataFrame, stored: dict, horizon: int) -> None:
    """Stop unless these runs are the backtest's: same count per fold and the same persistence MAE."""
    counts = pd.Series([f for f, _ in runs]).value_counts().sort_index().tolist()
    expected = [f["recursive_origins"] for f in stored["folds"]]
    if counts != expected:
        raise ValueError(f"forecast runs per fold {counts} != stored backtest {expected}")
    errs = []
    for fold, origin in runs:
        e = horizon_errors(baseline_forecasts(raw, origin, horizon)["persistence"], raw, origin)
        e["fold"] = fold
        errs.append(e)
    ours = summarize(pd.concat(errs), horizon)
    for target in GENERATION_COLUMNS:
        for bucket, v in stored["targets"][target]["recursive_mae_by_horizon"].items():
            if not np.isclose(ours[target][bucket]["MAE_mean"], v["persistence_MAE"], rtol=1e-9):
                raise ValueError(f"persistence MAE differs for {target} {bucket}: "
                                 f"{ours[target][bucket]['MAE_mean']} vs stored {v['persistence_MAE']}")


def run(device: str = "cpu", skip_chronos: bool = False) -> dict:
    d = settings.PROCESSED_DATA_DIR
    features = pd.read_parquet(d / "features.parquet")
    raw = pd.read_parquet(d / "master_dataset.parquet")[GENERATION_COLUMNS + WEATHER]
    prev_path = d / "weather_previous_runs.parquet"
    previous_runs = pd.read_parquet(prev_path) if prev_path.exists() else None
    stored = json.loads((settings.MODELS_DIR / "backtest_results.json").read_text())
    horizon = stored["horizon_hours"]

    runs = backtest_runs(stored, features.index, previous_runs, settings.TEST_SIZE_HOURS)
    check_same_runs(runs, raw, stored, horizon)
    log.info(f"{len(runs)} forecast runs, identical to the stored backtest (persistence MAE matches)")

    forecasts = {"holt_winters": {}}
    for _, origin in runs:
        hist = raw.loc[:origin]
        index = pd.date_range(origin + timedelta(hours=1), periods=horizon, freq="h")
        forecasts["holt_winters"][origin] = pd.DataFrame(
            {t: holt_winters_forecast(hist[t], horizon) for t in GENERATION_COLUMNS}, index=index)
    if not skip_chronos:
        pipeline = load_chronos(device)
        for name, with_weather in (("chronos2", False), ("chronos2_weather", True)):
            forecasts[name] = chronos_forecasts(pipeline, runs, raw, previous_runs, horizon, with_weather)
            log.info(f"{name}: {len(forecasts[name])} runs forecast")

    results = {"runs": len(runs), "model": CHRONOS_MODEL, "device": device, "models": {}}
    for name, by_origin in forecasts.items():
        errs = []
        for fold, origin in runs:
            e = horizon_errors(by_origin[origin], raw, origin)
            e["fold"] = fold
            errs.append(e)
        results["models"][name] = summarize(pd.concat(errs), horizon)
    out = settings.MODELS_DIR / "foundation_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(markdown_table(results, stored))
    log.info(f"wrote {out}")
    return results


def markdown_table(results: dict, stored: dict) -> str:
    """One row per target and lead bucket: XGBoost, Chronos-2 (both), Holt-Winters, the two baselines."""
    names = [n for n in ("chronos2_weather", "chronos2", "holt_winters") if n in results["models"]]
    head = ["Target", "Lead", "XGBoost"] + names + ["persistence", "seasonal naive"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for target in GENERATION_COLUMNS:
        for bucket, x in stored["targets"][target]["recursive_mae_by_horizon"].items():
            cells = [f"{x['MAE_mean']:.0f} ±{x['MAE_std_across_folds']:.0f}"]
            cells += [f"{results['models'][n][target][bucket]['MAE_mean']:.0f} "
                      f"±{results['models'][n][target][bucket]['MAE_std_across_folds']:.0f}" for n in names]
            cells += [f"{x['persistence_MAE']:.0f}", f"{x['seasonal_naive_MAE']:.0f}"]
            lines.append("| " + " | ".join([target, bucket] + cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    ap.add_argument("--skip-chronos", action="store_true", help="only Holt-Winters (no torch needed)")
    a = ap.parse_args()
    run(a.device, a.skip_chronos)
