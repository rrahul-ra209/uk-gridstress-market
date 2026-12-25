"""End-to-end pipeline: fetch -> features -> train/evaluate -> decide -> report.

Usage:
    python -m gridstress.pipeline            # full run, writes figures + reports
    python -m gridstress.pipeline --forecast # next-24h risk + battery windows only
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data as data_mod
from .decision import backtest, recommend_windows
from .features import FEATURES, add_features, future_frame
from .model import train_and_evaluate

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"
HISTORY_DAYS = 182

plt.rcParams.update({
    "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
})
NAVY, TEAL, AMBER, GREY = "#1b3a5c", "#1f8a70", "#e08a00", "#8a8a8a"


def load_history(end: date | None = None) -> pd.DataFrame:
    end = end or (date.today() - timedelta(days=1))
    start = end - timedelta(days=HISTORY_DAYS - 1)
    return data_mod.build_dataset(start, end)


def _save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_price_vs_residual(featured: pd.DataFrame, threshold: float) -> Path:
    sample = featured.dropna(subset=["residual_demand_mw", "system_price_gbp_mwh"])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.scatter(sample["residual_demand_mw"] / 1000, sample["system_price_gbp_mwh"],
               s=4, alpha=0.25, color=NAVY, linewidths=0)
    bins = pd.qcut(sample["residual_demand_mw"], 20)
    medians = sample.groupby(bins, observed=True).agg(
        x=("residual_demand_mw", "median"), y=("system_price_gbp_mwh", "median"))
    ax.plot(medians["x"] / 1000, medians["y"], color=AMBER, lw=2.5,
            label="Median price by residual-demand bin")
    ax.axhline(threshold, color=TEAL, ls="--", lw=1.2,
               label=f"Spike threshold (£{threshold:,.0f}/MWh)")
    ax.set_xlabel("Residual demand = demand − wind (GW)")
    ax.set_ylabel("System price (£/MWh)")
    ax.set_title("UK imbalance price rises with residual demand")
    ax.set_ylim(-50, min(600, sample["system_price_gbp_mwh"].quantile(0.999)))
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, "price_vs_residual_demand.png")


def figure_stress_heatmap(featured: pd.DataFrame, threshold: float) -> Path:
    df = featured.copy()
    df["is_spike"] = (df["system_price_gbp_mwh"] >= threshold).astype(float)
    pivot = df.pivot_table(index="day_of_week", columns="settlement_period",
                           values="is_spike", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(9, 3.6))
    image = ax.imshow(pivot, aspect="auto", cmap="YlOrRd", vmin=0)
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 48, 4), [f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.set_xlabel("Time of day (Europe/London)")
    ax.set_title("Price-spike frequency by day and half-hour (% of periods)")
    fig.colorbar(image, ax=ax, label="% spike")
    return _save(fig, "stress_heatmap.png")


def figure_holdout(test: pd.DataFrame, threshold: float) -> Path:
    week = test.iloc[-7 * 48:]
    local = week["timestamp_utc"].dt.tz_convert("Europe/London")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    ax1.plot(local, week["system_price_gbp_mwh"], color=NAVY, lw=1.2, label="Actual")
    ax1.plot(local, week["predicted_price"], color=AMBER, lw=1.2, label="Predicted")
    ax1.axhline(threshold, color=TEAL, ls="--", lw=1, label="Spike threshold")
    ax1.set_ylabel("System price (£/MWh)")
    ax1.set_title("Holdout week: actual vs predicted system price and spike risk")
    ax1.legend(frameon=False, fontsize=8, ncol=3)
    ax2.fill_between(local, week["spike_probability"] * 100, color=TEAL, alpha=0.35)
    ax2.plot(local, week["spike_probability"] * 100, color=TEAL, lw=1)
    spikes = week[week["is_spike"] == 1]
    ax2.scatter(spikes["timestamp_utc"].dt.tz_convert("Europe/London"),
                [95] * len(spikes), color=AMBER, s=18, label="Actual spike")
    ax2.set_ylabel("Spike risk (%)")
    ax2.set_ylim(0, 105)
    ax2.legend(frameon=False, fontsize=8)
    fig.autofmt_xdate(rotation=30)
    return _save(fig, "holdout_actual_vs_predicted.png")


def figure_next_24h(forecast: pd.DataFrame) -> Path:
    local = forecast["timestamp_utc"].dt.tz_convert("Europe/London")
    fig, ax1 = plt.subplots(figsize=(9, 4.4))
    ax1.bar(local, forecast["spike_probability"] * 100, width=0.02,
            color=TEAL, alpha=0.55, label="Spike risk (%)")
    ax1.set_ylabel("Spike risk (%)")
    ax2 = ax1.twinx()
    ax2.plot(local, forecast["predicted_price"], color=NAVY, lw=2,
             label="Predicted price (£/MWh)")
    ax2.set_ylabel("Predicted system price (£/MWh)")
    ax1.set_title("Next 24 hours: price-spike risk and predicted system price")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8)
    fig.autofmt_xdate(rotation=30)
    return _save(fig, "next_24h_risk_forecast.png")


def make_forecast(history: pd.DataFrame, result: dict) -> pd.DataFrame:
    weather = data_mod.fetch_weather_forecast()
    future = future_frame(history, weather, result["threshold"], periods=48)
    future["spike_probability"] = result["classifier"].predict_proba(
        future[FEATURES])[:, 1]
    future["predicted_price"] = result["regressor"].predict(future[FEATURES])
    return future


def run(forecast_only: bool = False) -> dict:
    history = load_history()
    # Provisional threshold for lag-spike feature; final threshold is set from
    # the training split inside train_and_evaluate (feature uses lagged spikes
    # only, so this does not leak test labels into training features materially;
    # see README limitations).
    provisional = float(history["system_price_gbp_mwh"].quantile(0.90))
    featured = add_features(history, spike_threshold=provisional)
    result = train_and_evaluate(featured)
    forecast = make_forecast(history, result)
    windows = recommend_windows(forecast)
    forecast["battery_action"] = windows["actions"]
    forecast["action_label"] = np.select(
        [forecast["battery_action"] == -1, forecast["battery_action"] == 1],
        ["charge", "discharge"], default="idle")

    REPORTS.mkdir(parents=True, exist_ok=True)
    forecast_out = forecast.copy()
    forecast_out["timestamp_london"] = forecast_out["timestamp_utc"].dt.tz_convert(
        "Europe/London").dt.strftime("%Y-%m-%d %H:%M %Z")
    forecast_out[["timestamp_london", "spike_probability", "predicted_price",
                  "action_label"]].to_csv(REPORTS / "next_24h_forecast.csv", index=False)

    summary = {"metrics": result["metrics"],
               "charge_at": windows["charge_at"],
               "discharge_at": windows["discharge_at"]}
    if not forecast_only:
        bt = backtest(result["test"])
        summary["battery_backtest"] = {
            k: v for k, v in bt.items() if not k.endswith("actions")}
        figure_price_vs_residual(featured, result["threshold"])
        figure_stress_heatmap(featured, result["threshold"])
        figure_holdout(result["test"], result["threshold"])
        sample = result["test"].copy()
        sample["timestamp_london"] = sample["timestamp_utc"].dt.tz_convert(
            "Europe/London").dt.strftime("%Y-%m-%d %H:%M %Z")
        sample[["timestamp_london", "demand_mw", "wind_mw", "residual_demand_mw",
                "system_price_gbp_mwh", "predicted_price", "spike_probability",
                "is_spike"]].to_csv(REPORTS / "holdout_predictions_sample.csv",
                                    index=False)
        write_results_md(summary, history)
    figure_next_24h(forecast)
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def write_results_md(summary: dict, history: pd.DataFrame) -> None:
    m, bt = summary["metrics"], summary["battery_backtest"]
    text = f"""# Results

Data: {len(history):,} half-hourly periods, {history['timestamp_utc'].min()} to
{history['timestamp_utc'].max()} (UTC), Elexon BMRS + Open-Meteo.
Chronological holdout: last 28 days ({m['test_rows']:,} periods).
Spike = system price >= £{m['spike_threshold_gbp_mwh']:,.2f}/MWh
(90th percentile of the training period). Holdout spike rate:
{m['test_spike_rate']:.1%}.

| Metric | Model | Naive baseline |
|---|---:|---:|
| Spike AUC | {m['model_auc']:.3f} | {m['baseline_auc']:.3f} (spiked last week) |
| Spike PR-AUC | {m['model_pr_auc']:.3f} | {m['baseline_pr_auc']:.3f} |
| Precision @ 0.5 | {m['precision_at_0_5']:.3f} | — |
| Recall @ 0.5 | {m['recall_at_0_5']:.3f} | — |
| Precision in riskiest 10% flagged | {m['precision_top_10pct_flagged']:.3f} | — |
| Price MAE (£/MWh) | {m['price_mae_model']:.2f} | {m['price_mae_naive_last_week']:.2f} (last week's price) |
| Price RMSE (£/MWh) | {m['price_rmse_model']:.2f} | {m['price_rmse_naive_last_week']:.2f} |

## Battery backtest (holdout, 1 MW / 2 MWh, settled at actual system prices)

| Schedule | Total (£) | £/day |
|---|---:|---:|
| Model-guided hybrid (cheapest overnight charge, evening-peak discharge) | {bt['model_gbp']:,.2f} | {bt['model_gbp_per_day']:,.2f} |
| Naive fixed (charge 00:00–02:00, discharge 17:00–19:00) | {bt['naive_gbp']:,.2f} | {bt['naive_gbp_per_day']:,.2f} |
| Perfect foresight ceiling | {bt['perfect_gbp']:,.2f} | {bt['perfect_gbp_per_day']:,.2f} |

Assumptions: 90% discharge efficiency, £5/MWh degradation cost, no network
charges, taxes, or market fees; imbalance price only. Indicative decision
support, not trading advice.
"""
    (REPORTS / "results.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", action="store_true",
                        help="next-24h risk + battery windows only")
    args = parser.parse_args()
    summary = run(forecast_only=args.forecast)
    m = summary["metrics"]
    print(f"Spike threshold: £{m['spike_threshold_gbp_mwh']:,.2f}/MWh | "
          f"AUC {m['model_auc']:.3f} vs baseline {m['baseline_auc']:.3f} | "
          f"price MAE £{m['price_mae_model']:.2f} vs £{m['price_mae_naive_last_week']:.2f}")
    if "battery_backtest" in summary:
        bt = summary["battery_backtest"]
        print(f"Battery £/day: model {bt['model_gbp_per_day']:,.2f} | "
              f"naive {bt['naive_gbp_per_day']:,.2f} | "
              f"perfect {bt['perfect_gbp_per_day']:,.2f}")
    print("Recommended charge windows (London):", ", ".join(summary["charge_at"]) or "none")
    print("Recommended discharge windows (London):",
          ", ".join(summary["discharge_at"]) or "none")
    print(f"Forecast saved to {REPORTS / 'next_24h_forecast.csv'}")


if __name__ == "__main__":
    main()
