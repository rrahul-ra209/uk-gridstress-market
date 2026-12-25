# Results

Data: 8,738 half-hourly periods, 2026-06-25 23:00:00+00:00 to
2026-12-24 23:30:00+00:00 (UTC), Elexon BMRS + Open-Meteo.
Chronological holdout: last 28 days (1,344 periods).
Spike = system price >= £229.34/MWh
(90th percentile of the training period). Holdout spike rate:
11.9%.

| Metric | Model | Naive baseline |
|---|---:|---:|
| Spike AUC | 0.746 | 0.615 (spiked last week) |
| Spike PR-AUC | 0.232 | 0.169 |
| Precision @ 0.5 | 0.240 | — |
| Recall @ 0.5 | 0.369 | — |
| Precision in riskiest 10% flagged | 0.246 | — |
| Price MAE (£/MWh) | 52.00 | 57.66 (last week's price) |
| Price RMSE (£/MWh) | 67.85 | 78.89 |

## Battery backtest (holdout, 1 MW / 2 MWh, settled at actual system prices)

| Schedule | Total (£) | £/day |
|---|---:|---:|
| Model-guided hybrid (cheapest overnight charge, evening-peak discharge) | 1,371.97 | 49.00 |
| Naive fixed (charge 00:00–02:00, discharge 17:00–19:00) | 1,241.63 | 44.34 |
| Perfect foresight ceiling | 6,387.59 | 228.13 |

Assumptions: 90% discharge efficiency, £5/MWh degradation cost, no network
charges, taxes, or market fees; imbalance price only. Indicative decision
support, not trading advice.
