"""Stress features for imbalance price-spike risk.

Leakage rule: every market feature at time t uses only information from
t-48 periods (yesterday, same half-hour) or earlier, so the model can be run
a day ahead. Weather at t is the forecast for t in live use (archive actuals
are the backtest proxy). Calendar features are known in advance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_DAY = 48
PERIODS_PER_WEEK = 336

FEATURES = [
    "period_sin", "period_cos", "day_of_week", "is_weekend", "month",
    "temperature_c", "heating_degree", "cooling_degree", "wind_speed_kmh",
    "demand_lag_1d", "demand_lag_7d", "demand_ramp_1d",
    "wind_lag_1d", "wind_share_lag_1d",
    "residual_demand_lag_1d", "residual_demand_lag_7d",
    "residual_demand_roll_7d",
    "price_lag_1d", "price_lag_7d", "price_roll_mean_7d", "price_roll_max_7d",
    "spike_lag_7d", "is_bank_holiday",
]


def add_features(df: pd.DataFrame, spike_threshold: float | None = None) -> pd.DataFrame:
    out = df.copy().sort_values("timestamp_utc").reset_index(drop=True)
    local = out["timestamp_utc"].dt.tz_convert("Europe/London")
    period = local.dt.hour * 2 + local.dt.minute // 30
    out["settlement_period"] = period + 1
    out["period_sin"] = np.sin(2 * np.pi * period / PERIODS_PER_DAY)
    out["period_cos"] = np.cos(2 * np.pi * period / PERIODS_PER_DAY)
    out["day_of_week"] = local.dt.weekday
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["month"] = local.dt.month
    # England & Wales bank holidays (known a day ahead; demand drops sharply).
    holidays = {
        "2026-01-01", "2026-04-03", "2026-04-06", "2026-05-04", "2026-05-25",
        "2026-08-31", "2026-12-25", "2026-12-28",
        "2027-01-01", "2027-03-26", "2027-03-29", "2027-05-03", "2027-05-31",
        "2027-08-30", "2027-12-27", "2027-12-28",
    }
    out["is_bank_holiday"] = local.dt.strftime("%Y-%m-%d").isin(holidays).astype(int)
    out["heating_degree"] = np.clip(15.5 - out["temperature_c"], 0, None)
    out["cooling_degree"] = np.clip(out["temperature_c"] - 22.0, 0, None)

    out["residual_demand_mw"] = out["demand_mw"] - out["wind_mw"]
    out["wind_share"] = out["wind_mw"] / out["demand_mw"]

    d = PERIODS_PER_DAY
    w = PERIODS_PER_WEEK
    out["demand_lag_1d"] = out["demand_mw"].shift(d)
    out["demand_lag_7d"] = out["demand_mw"].shift(w)
    # Yesterday's ramp into this half-hour (known a day ahead).
    out["demand_ramp_1d"] = out["demand_mw"].shift(d) - out["demand_mw"].shift(d + 2)
    out["wind_lag_1d"] = out["wind_mw"].shift(d)
    out["wind_share_lag_1d"] = out["wind_share"].shift(d)
    out["residual_demand_lag_1d"] = out["residual_demand_mw"].shift(d)
    out["residual_demand_lag_7d"] = out["residual_demand_mw"].shift(w)
    out["residual_demand_roll_7d"] = (
        out["residual_demand_mw"].shift(d).rolling(w, min_periods=d).mean())
    out["price_lag_1d"] = out["system_price_gbp_mwh"].shift(d)
    out["price_lag_7d"] = out["system_price_gbp_mwh"].shift(w)
    out["residual_demand_lag_2d"] = out["residual_demand_mw"].shift(2 * d)
    out["price_lag_2d"] = out["system_price_gbp_mwh"].shift(2 * d)
    out["demand_roll_mean_7d"] = out["demand_mw"].shift(d).rolling(w, min_periods=d).mean()
    shifted_price = out["system_price_gbp_mwh"].shift(d)
    out["price_roll_mean_7d"] = shifted_price.rolling(w, min_periods=d).mean()
    out["price_roll_max_7d"] = shifted_price.rolling(w, min_periods=d).max()
    if spike_threshold is not None:
        out["is_spike"] = (out["system_price_gbp_mwh"] >= spike_threshold).astype(int)
        out["spike_lag_7d"] = out["is_spike"].shift(w)
    else:
        out["spike_lag_7d"] = np.nan
    return out


def future_frame(history: pd.DataFrame, weather_forecast: pd.DataFrame,
                 spike_threshold: float, periods: int = 48) -> pd.DataFrame:
    """Build feature rows for the next `periods` half-hours after history ends.

    Future demand/price/wind are unknown, so they are NaN; lag features still
    resolve from history because the horizon (48) equals the minimum lag.
    """
    last = history["timestamp_utc"].max()
    future_ts = pd.date_range(last + pd.Timedelta(minutes=30),
                              periods=periods, freq="30min", tz="UTC")
    future = pd.DataFrame({"timestamp_utc": future_ts})
    for col in ("demand_mw", "system_price_gbp_mwh", "wind_mw",
                "net_imbalance_volume_mwh"):
        future[col] = np.nan
    future = future.merge(weather_forecast, on="timestamp_utc", how="left")
    combined = pd.concat([history, future], ignore_index=True)
    featured = add_features(combined, spike_threshold=spike_threshold)
    return featured[featured["timestamp_utc"] > last].reset_index(drop=True)
