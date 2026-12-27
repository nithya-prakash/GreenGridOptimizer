# GreenGrid Optimizer

Hourly forecasts of German wind (onshore, offshore) and solar generation, 1 to 72 hours ahead, with SHAP explanations, a FastAPI service, a Streamlit dashboard and an optional LLM chat.

[![CI](https://github.com/nithya-prakash/GreenGridOptimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/nithya-prakash/GreenGridOptimizer/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![License MIT](https://img.shields.io/badge/license-MIT-green)

**Daily forecast page:** [nithya-prakash.github.io/GreenGridOptimizer](https://nithya-prakash.github.io/GreenGridOptimizer/), rebuilt every morning by a scheduled GitHub Actions run (fresh SMARD and Open-Meteo data, retrain, 72 h forecast). Every forecast is kept and scored against persistence and seasonal naive once SMARD publishes the real numbers; the page shows how many days in a row it has updated.

![Dashboard: changing the forecast horizon recomputes the 1-72h forecast](docs/dashboard.gif)

*Local instance. The yellow banner is the staleness warning: the local data ends 2026-09-26 and was not refreshed for the recording.*

## Results

Walk-forward backtest (`src/evaluation/backtest.py`, `models/backtest_results.json`): 120 days (2026-05-29 to 2026-09-26), 4 expanding-window folds with 1-week test windows, models and XGBoost hyperparameters re-trained per fold. Forecasts start every 7h and run 72h ahead (86 runs). Weather is lead-matched: a step L hours ahead uses the forecast issued about L//24 days earlier (Open-Meteo Previous Runs API).

MAE in MW by lead time: model ± std across folds / persistence / seasonal naive (same hour, last observed day). Bold is best.

| Lead time | wind_onshore (mean 10.6 GW) | wind_offshore (mean 2.5 GW) | solar (mean 14.9 GW) |
|---|---|---|---|
| 1h | 1342 ±537 / **1192** / 7951 | **316** ±39 / 328 / 1366 | **1056** ±265 / 3009 / 2651 |
| 2–6h | **2959** ±539 / 3526 / 7792 | **592** ±128 / 773 / 1411 | **1326** ±197 / 12031 / 2695 |
| 7–24h | **3966** ±970 / 6779 / 8045 | **794** ±67 / 1356 / 1437 | **1359** ±222 / 17101 / 2680 |
| 25–48h | **3783** ±559 / 9881 / 10855 | **857** ±69 / 1417 / 1483 | **1568** ±56 / 15555 / 3100 |
| 49–72h | **4093** ±593 / 10634 / 10694 | **863** ±113 / 1490 / 1547 | **1618** ±201 / 15637 / 2980 |

- From 2h ahead the model beats both baselines on all three sources (1.7-2.6x better than the stronger baseline at 25-72h).
- **At 1h, onshore wind loses to persistence** (1342 vs 1192 MW) and offshore only ties it (316 vs 328).
- Single holdout week, 1h ahead (MLflow, MAE MW, onshore / offshore / solar): XGBoost 1021 / 314 / 1137 vs Prophet with regressors 3209 / 1241 / 2252. XGBoost is served. Not comparable with the table above.

**Zero-shot Chronos-2 vs XGBoost on the same 86 runs** (`src/evaluation/foundation.py`, `models/foundation_results.json`). [Chronos-2](https://huggingface.co/amazon/chronos-2) (Amazon, 120M parameters, Apache-2.0) forecasts every run without any training on this data, once from the target's history alone and once with the 13 weather columns as covariates: their history plus the same lead-matched forecasts XGBoost gets. A statsmodels Holt-Winters model (24 h season, refit per run) is the classical baseline. The script rebuilds the runs from the stored folds and stops unless its persistence MAE equals the table above to the last digit; it did. XGBoost is not re-run.

MAE in MW, each cell: XGBoost / Chronos-2 with weather / Chronos-2 history only / Holt-Winters. Bold is best.

| Lead time | wind_onshore | wind_offshore | solar |
|---|---|---|---|
| 1h | 1342 / **732** / 810 / 1148 | 316 / 306 / **305** / 332 | 1056 / **682** / 718 / 702 |
| 2–6h | 2959 / **1862** / 2822 / 3472 | 592 / **563** / 714 / 778 | 1326 / **1103** / 1772 / 2160 |
| 7–24h | 3966 / **2280** / 5968 / 6741 | 794 / **738** / 1175 / 1361 | 1359 / **1202** / 2671 / 3468 |
| 25–48h | 3783 / **2283** / 8108 / 9857 | 857 / **848** / 1319 / 1427 | 1568 / **1408** / 2870 / 3810 |
| 49–72h | 4093 / **2743** / 8359 / 10628 | **863** / 908 / 1347 / 1491 | 1618 / **1546** / 2683 / 3664 |

- **Chronos-2 with weather is lower than the tuned XGBoost in 14 of 15 cells.** Onshore wind: 33–45% lower at every lead (25–48h: 2,283 vs 3,783 MW, ± 381 vs ± 559 across folds), which also removes XGBoost's 1h loss to persistence. Solar: 35% lower at 1h, 4–17% from 2h. Offshore: within ± 7%, inside the fold spread, so a tie.
- **Without weather, Chronos-2 beats persistence and seasonal naive at every lead, and Holt-Winters everywhere except solar at 1h** (718 vs 702 MW). It loses to XGBoost from 7h for onshore wind and from 2h for offshore and solar: the weather forecasts carry the long-lead skill.
- **Holt-Winters** is close to persistence for wind (wind has little daily rhythm); for solar it beats XGBoost at 1h (702 vs 1056 MW).
- **Checked for leakage:** each run's context ends at its origin hour, and the future weather is the lead-matched forecast (both covered by tests); Chronos-2's weights were published in October 2025, before this data (May to September 2026).
- **Limits:** one run of 86 forecasts from four late-summer weeks. XGBoost's per-run errors are not stored, so there is no paired significance test. XGBoost stays the served model; serving Chronos-2 is untried, and so is the newer Chronos-3. Cost: 5.5 min on an M4 CPU for the 258 forecasts with weather, 1 min without.

| Check | Result |
|---|---|
| Tests | 100 pass, `ruff check .` clean |
| Load test (20 users, 60 s, local, M4) | 1234 requests, **0 errors**, 20.9 req/s, median 9 ms, p95 150 ms, p99 330 ms; first uncached `/forecast` up to 4.4 s |
| Kubernetes manifests | `kubeconform` valid (6 resources); **never applied to a cluster** |
| Live ENTSO-E, live Claude chat | **not tested** (no keys) |

## Quickstart

```bash
docker compose up --build        # API :8000, dashboard :8501, updater; all on 127.0.0.1
```

No `.env` needed. On first start the updater ingests 120 days and trains the models, then refreshes data every 6h and retrains weekly (a failed refresh keeps the last good state). MLflow UI is opt-in: `docker compose --profile dev-tools up mlflow`.

| Optional variable | Purpose |
|---|---|
| `ENTSOE_API_KEY` | ENTSO-E data; without it SMARD is used |
| `ANTHROPIC_API_KEY`, `API_AUTH_TOKEN` | enable `/chat`; the token (`X-API-Key`) is required whenever the key is set |
| `CORS_ORIGINS` | allowed origins, default `http://localhost:8501` |

No hosted deployment. A Hugging Face Space packaging (`GreenGridOptimizer-space`) was deferred and is not deployed. Kubernetes: [k8s/](k8s/README.md).

## How it works

```mermaid
flowchart LR
  S[SMARD] --> I[Ingestion]
  E[ENTSO-E, optional] -.-> I
  W[Open-Meteo, 6 land + 2 offshore sites] --> I
  I --> F[Features] --> T[XGBoost vs Prophet] --> R[Recursive + direct solar forecaster]
  R --> A[FastAPI] --> D[Streamlit]
  A --> H[SHAP]
  A -.-> C[Claude chat]
  T --> M[(MLflow)]
```

- **Data**: SMARD generation (verified path; ENTSO-E is tried first when keyed). Models train on archived *forecast* weather, so training sees the same imperfect inputs as serving. Ingestion checks physics (solar about 0 at night).
- **Wind**: recursive; each step predicts t+1 and feeds it back (`src/models/recursive.py`, the function the backtest evaluates).
- **Solar**: 1h model for the first step, then a direct multi-horizon model (`src/models/solar_direct.py`). Recursive solar lost to seasonal naive beyond about 6h.
- **MLflow**: `src/models/trainer.py` logs one run per model and source (experiment `GreenGrid_Forecasting`, `mlruns/mlflow.db`): MAE, MAPE, R2, RMSE plus `model_type`, `use_regressors` and XGBoost hyperparameters. No model artifacts are logged; the served model is a pickle in `models/production/`.
- **Prediction intervals**: `/forecast` also returns a 90% split-conformal interval per target and hour (`*_lower_mw`, `*_upper_mw`), from quantiles of the backtest's absolute errors per lead-time bucket (`models/forecast_intervals.json`, written by the backtest). Coverage on one held-out fold, calibrated on earlier folds: onshore 91-100%, offshore 77-97%, solar 85-91% against a 90% target. Only one week is held out, so treat the intervals as approximate.
- **Battery dispatch**: `/forecast/dispatch?power_mw=...&capacity_mwh=...` schedules a battery to firm the forecast total toward its mean, as a linear program (`src/optimization/dispatch.py`, `scipy.optimize.linprog`, energy-neutral, with round-trip losses). It firms the *forecast*, not price arbitrage; real gains depend on forecast error.
- **Chat**: answers questions grounded in the forecast, actuals and SHAP data on screen.

Stack: FastAPI, Streamlit, XGBoost, Prophet, statsmodels, Chronos-2 (evaluation only), SHAP, MLflow, Docker Compose, GitHub Actions (daily schedule) and GitHub Pages.

## Usage

```bash
curl "localhost:8000/forecast?hours_ahead=48"
curl "localhost:8000/forecast/explain?target=solar"
curl "localhost:8000/forecast/dispatch?power_mw=500&capacity_mwh=1000"
curl localhost:8000/historical?limit=168    # also: /backtest /metrics /model/info /data/status
curl -X POST localhost:8000/chat -H "X-API-Key: $API_AUTH_TOKEN" -H 'content-type: application/json' -d '{"message": "Why is solar low tomorrow?"}'
python -m src.jobs.refresh --once           # ingest, features, train, as the updater does
python -m src.jobs.daily_page               # the daily page: refresh, train, forecast, score; writes site/
python -m src.evaluation.backtest           # optional, about 5 min
pip install -r requirements-foundation.txt && python -m src.evaluation.foundation   # Chronos-2 vs XGBoost, about 7 min, downloads 477 MB
```

API docs at http://localhost:8000/docs. **Power BI / Tableau**: `python -m scripts.export_bi` writes five star-schema CSVs to `bi/` (about 260 KB); schema, relationships and measures in [docs/powerbi.md](docs/powerbi.md). No `.pbix` included.

## Evaluation method

- **Two data bugs the evaluation surfaced, both fixed.** (1) Until 2026-09-26 the SMARD client used wrong filter IDs: "onshore" was photovoltaics, "offshore" hard coal, "solar" pumped storage. (2) Open-Meteo labels radiation by the end of the hour, SMARD by the start, so the join was one hour off; fixing it raised 1h solar MAE from about 840 to 1060 MW and improved every other lead.
- **A third bug, found by the daily page:** the feature step's leakage check required the correlation of onshore wind with the next hour to stay below 0.99. December's smooth wind reaches 0.994 on correctly built targets, so every refresh on winter data crashed, the `updater` service included. It now checks the real risk instead: each target must equal the next hour's value and must not be the same hour's (`check_targets`, with tests), and the features file is only replaced after the checks pass.
- **Load test** (`loadtest/locustfile.py`): mixed read traffic, 20 users, 60 s, one uvicorn process on an M4, `API_AUTH_TOKEN` set so the rate limiter is not measured. Median / p95 ms: `/forecast` 7 / 110, `/forecast/explain` 73 / 210, `/historical` 12 / 78. `/forecast` p99 (2.0 s) is the first uncached computation, which calls Open-Meteo. Not a capacity number.
- The first run found a real bug: concurrent requests saw a half-filled model dict and `/forecast` returned 500. Fixed in `src/api/routes.py` with a regression test; the numbers above are after the fix.

```bash
pip install locust && API_AUTH_TOKEN=... locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 20 -r 5 -t 60s
```

## Feature status

| Feature | Status |
|---|---|
| SMARD + Open-Meteo ingestion, recursive wind and direct solar forecasting, SHAP, conformal intervals, battery dispatch LP, updater service | implemented, tested, backtested |
| Daily forecast page (`src/jobs/daily_page.py`, `.github/workflows/daily-page.yml`) | implemented, tested, run once locally from a clean copy (about 2 min); the page shows its own run history |
| Chronos-2 and Holt-Winters comparison | implemented, tested, run once on the backtest's 86 runs; evaluation only, not served |
| MLflow tracking | implemented (metrics and parameters only) |
| BI export | implemented, tested; no `.pbix` |
| Kubernetes manifests | validated with `kubeconform` only; **not applied to a cluster** |
| ENTSO-E client | parsing tested on a fixture; **never run with a live key** |
| Claude chat | auth, limits and request handling tested; **never run against the live API** |
| Hosted deployment | the static daily page only (GitHub Pages); **the API and dashboard are not hosted** |

## Limitations

- About 4 months of data and 4 folds: wide error bars, no full seasonal cycle.
- At 1h, XGBoost's onshore wind does not beat persistence (Chronos-2 does, but is not served). A persistence blend is untried, as is a direct wind model.
- Chronos-2 runs on the CPU only here: on macOS the Apple-GPU backend crashed, and torch must load before XGBoost or the process crashes (two OpenMP runtimes), which `foundation.py` handles.
- Lead-matched weather is matched to the day, not the exact model run; weather sites are hand-weighted, not capacity-weighted.
- Prophet metrics in MLflow are single-holdout and not comparable with the walk-forward table.
- Daily page: SMARD publishes about 1.5 days late, so forecasts start at the last published hour and are scored about two days later; one day's error says little. GitHub may start scheduled runs late and pauses them after 60 days without repository activity. The history lives in the published `history.json` (nothing is committed daily), with each run's copy kept as a 90-day workflow artifact; a failed read of the page stops the run rather than starting an empty history. The offshore forecast flattens out after a few hours, and the solar interval stays wide at night (the intervals come from backtest errors per lead time, not per hour of day).
- Read endpoints are public by design (rate limited per IP). Use a TLS proxy before exposing the stack, and keep MLflow private (unauthenticated).

## Repository layout

```
src/  ingestion, features, models, evaluation, explainability, api, jobs   frontend/  Streamlit
configs/  pipeline.yaml    models/  backtest and Chronos-2 results   bi/  CSV export   docs/  powerbi.md, GIF, daily/ (page template)
k8s/  manifests            loadtest/  Locust           locks/  hash-pinned lockfiles   tests/  scripts/
```

## Checks

```bash
docker build --build-arg INSTALL_DEV=true -t greengrid:dev . && docker run --rm greengrid:dev python -m pytest tests/
ruff check .
kubectl kustomize k8s | kubeconform -strict -summary -kubernetes-version 1.30.0
```

CI runs lint, the Docker build and tests, a check that no `.env`/data/`.git` is in the image, `kubeconform`, and a `docker compose up` smoke test on a clean checkout. Lockfiles: regenerate with `scripts/lock.sh`.

## Roadmap

Serving Chronos-2 with weather (it beat XGBoost in the backtest) or a blend of both, a persistence blend for the first hours, a direct wind model, more seasons of data, a live ENTSO-E test. Context: German grid operators spent EUR 2.77 billion on congestion management in 2024 ([Clean Energy Wire](https://www.cleanenergywire.org/news/germanys-needs-and-costs-grid-management-down-2024-network-agency)).

## License and data sources

Code: MIT, see [LICENSE](LICENSE). The data keeps its own licences:

- **Generation data:** Bundesnetzagentur | [SMARD.de](https://www.smard.de), CC BY 4.0. The files in `bi/` contain data derived from it.
- **Weather data:** [Open-Meteo.com](https://open-meteo.com/), CC BY 4.0. Its free API is for [non-commercial use only](https://open-meteo.com/en/terms).
