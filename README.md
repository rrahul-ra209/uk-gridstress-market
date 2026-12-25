# GridStress UK — Imbalance Price-Spike Early Warning & Battery Dispatch Support

**A real-time decision-support system for the UK electricity market.** It warns
small battery operators and energy managers *when* the GB imbalance (system)
price is likely to spike in the next 24 hours, and turns that warning into a
practical charge/discharge plan — instead of leaving them to charge at peak
prices and miss the discharge window.

Built by **Rahul Belide** (MSc Big Data & Data Science Technology, London) as a
portfolio project using only free, no-key public data.

## The problem

Every half-hour, GB electricity supply and demand must balance. Parties who
are out of balance settle at the **system price**, which is set after the fact
and can spike sharply when demand is high, wind generation is low, and the
system is short. In the six months analysed here the system price averaged
£146/MWh but ranged from −£86 to £755/MWh. A small battery that charges during
a spike and sits idle through the evening peak destroys its own business case;
one that charges overnight and discharges into stress captures the spread.

Most public projects in this space forecast *demand* or optimise a large
trading battery with linear programming. GridStress UK is deliberately
different in combination: **residual-demand stress features** (demand minus
wind) → **spike-risk classification** (not just a price point forecast) → an
**explainable, operationally constrained dispatch rule** for a small
1 MW / 2 MWh battery, backtested honestly against a naive fixed schedule and a
perfect-foresight ceiling. It is decision support for a non-trader, not a
trading bot.

## Key results (chronological 28-day holdout, real data)

Data: **8,738 half-hourly periods, 26 Jun – 24 Dec 2026** (Elexon BMRS +
Open-Meteo). A "spike" is a system price ≥ **£229/MWh** (90th percentile of
the training period); 11.9% of holdout periods spiked.

| Metric | Model | Naive baseline |
|---|---:|---:|
| Spike-risk AUC | **0.746** | 0.615 (spiked at this time last week) |
| Spike PR-AUC | **0.232** | 0.169 |
| Precision in riskiest 10% of periods flagged | **0.246** (≈2× base rate) | — |
| Price MAE | **£52.00/MWh** | £57.66/MWh (last week's price) |
| Price RMSE | **£67.85/MWh** | £78.89/MWh |

Battery backtest (1 MW / 2 MWh, one cycle/day, settled at actual system
prices, 90% discharge efficiency, £5/MWh degradation):

| Schedule | £/day |
|---|---:|
| **Model-guided hybrid** (cheapest predicted overnight charge, highest predicted evening-peak discharge) | **£49.00** |
| Naive fixed (charge 00:00–02:00, discharge 17:00–19:00) | £44.34 |
| Perfect-foresight ceiling | £228.13 |

The model-guided schedule earned **~11% more per day than the naive schedule**
on unseen data — and the gap to perfect foresight shows how much headroom
better forecasts would unlock. Full numbers: [`reports/results.md`](reports/results.md).

## What the data shows

Imbalance price rises with **residual demand** (demand − wind): when the wind
isn't blowing and demand is high, gas and balancing actions set the price.

![System price vs residual demand](figures/price_vs_residual_demand.png)

Spikes concentrate in the morning ramp and, above all, the **16:00–20:00
evening peak** on weekdays:

![Spike frequency heatmap](figures/stress_heatmap.png)

Holdout performance (last week shown) and a live next-24h risk outlook:

![Holdout actual vs predicted](figures/holdout_actual_vs_predicted.png)

![Next 24h risk forecast](figures/next_24h_risk_forecast.png)

## How it works

```mermaid
flowchart LR
    A[Elexon BMRS API<br/>demand outturn, system price,<br/>wind generation] --> D[Half-hourly merge<br/>UTC, Europe/London calendar]
    B[Open-Meteo<br/>London temperature & wind] --> D
    D --> E[Stress features<br/>residual demand, wind share,<br/>ramps, lags, rolling price]
    E --> F[HistGradientBoosting<br/>spike classifier + price regressor]
    F --> G[Next-24h spike risk<br/>& predicted price]
    G --> H[Dispatch rule<br/>charge cheapest overnight,<br/>discharge evening peak]
    H --> I[Backtest vs naive<br/>& perfect foresight]
```

- **No leakage:** every market feature at time *t* uses data from *t−48*
  periods (yesterday, same half-hour) or earlier, so the system can genuinely
  run a day ahead. Weather at *t* is the forecast in live use.
- **Features:** residual demand (lag 1d/7d, 7-day rolling), wind share of
  demand, demand ramp, lagged/rolling system price, heating/cooling degree
  days, calendar (half-hour, weekday, weekend, bank holiday).
- **Models:** scikit-learn `HistGradientBoostingClassifier` for spike risk and
  `HistGradientBoostingRegressor` for price, evaluated on a chronological
  28-day holdout against naive baselines.
- **Decision layer:** one battery cycle per day; charge in the four cheapest
  predicted overnight half-hours, discharge in the four highest predicted
  evening-peak half-hours. (An unconstrained dynamic-programming schedule was
  also implemented in `decision.py`; it underperformed the constrained rule on
  validation, so the hybrid rule is the recommendation — see Limitations.)

## Data sources (free, no API key)

| Source | Endpoint | Used for |
|---|---|---|
| [Elexon BMRS](https://data.elexon.co.uk/bmrs/api/v1/demand/outturn) | `/demand/outturn` | National demand outturn (MW) |
| Elexon BMRS | `/balancing/settlement/system-prices/{date}` | Imbalance system price (£/MWh) |
| Elexon BMRS | `/generation/actual/per-type` | Wind generation, offshore + onshore (MW, hourly → interpolated) |
| [Open-Meteo](https://open-meteo.com/) | archive + forecast APIs | London temperature, wind speed |

## Run it

```bash
git clone https://github.com/rrahul-ra209/uk-gridstress-market.git
cd uk-gridstress-market
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full pipeline: fetch ~6 months of data, train, evaluate, backtest, figures
PYTHONPATH=src python -m gridstress.pipeline

# Just the next-24h risk outlook and recommended battery windows
PYTHONPATH=src python -m gridstress.pipeline --forecast

# Tests
pip install -r requirements-dev.txt && python -m pytest -q
```

Outputs land in `reports/` (`results.md`, `metrics.json`,
`next_24h_forecast.csv`, `holdout_predictions_sample.csv`) and `figures/`.
Raw/processed downloads are cached locally and gitignored.

## Project structure

```
src/gridstress/
  data.py       Elexon + Open-Meteo fetching, caching, half-hourly merge
  features.py   stress features with day-ahead leakage rules
  model.py      spike classifier + price regressor, chronological evaluation
  decision.py   battery dispatch rules (hybrid, naive, DP) and backtest
  pipeline.py   end-to-end CLI, figures, reports
tests/          unit tests for features and dispatch logic
figures/        generated charts (committed)
reports/        results, metrics, forecast and holdout sample CSVs
```

## Limitations (honest ones)

- Six months of data covering summer→winter; no full annual cycle, and the
  spike threshold is regime-dependent. The 25 Dec forecast, for example, is
  extrapolating into a bank holiday unlike most training days.
- Weather is London-only and archive actuals proxy for day-ahead forecasts in
  the backtest; national demand/wind forecasts (NESO/Elexon vintages) would be
  stronger features than lagged outturns.
- Battery economics ignore network charges, taxes, market fees and
  availability/ancillary-service revenue; imbalance price only. This is
  decision support, **not trading advice**.
- Price MAE is large in absolute terms because imbalance prices are genuinely
  spiky; the classifier's ranking (AUC/PR-AUC) is the more useful output.
- The lagged-spike feature uses a provisional full-sample threshold when
  building features; the evaluation threshold itself is set on training data
  only. Impact is minor but noted for correctness.

## Future work

- Add NESO demand forecasts and Elexon wind-forecast vintages as true
  day-ahead features; probabilistic (quantile) price forecasts.
- Walk-forward retraining and a live dashboard/alerts (e.g. "spike risk > 60%
  at 17:30 — discharge").
- Scale-out path: the half-hourly pipeline maps naturally onto Kafka
  ingestion + Spark feature computation if extended to per-asset or
  per-region (e.g. DNO-area) stress monitoring across the UK market.
- Stack revenue: Dynamic Containment/Moderation alongside imbalance arbitrage.

## Licence

MIT — see [LICENSE](LICENSE). Data: Elexon BMRS (open data) and Open-Meteo
(CC BY 4.0).
