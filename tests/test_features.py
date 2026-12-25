import numpy as np
import pandas as pd

from gridstress.features import FEATURES, add_features, future_frame


def sample_history(periods=48 * 21):
    ts = pd.date_range("2026-11-01", periods=periods, freq="30min", tz="UTC")
    rng = np.random.default_rng(7)
    demand = 30000 + 5000 * np.sin(np.arange(periods) / 48 * 2 * np.pi) + rng.normal(0, 300, periods)
    return pd.DataFrame({
        "timestamp_utc": ts,
        "demand_mw": demand,
        "wind_mw": rng.uniform(2000, 12000, periods),
        "system_price_gbp_mwh": rng.uniform(40, 180, periods),
        "net_imbalance_volume_mwh": rng.normal(0, 100, periods),
        "temperature_c": rng.uniform(2, 14, periods),
        "wind_speed_kmh": rng.uniform(5, 40, periods),
    })


def test_residual_demand_and_wind_share():
    featured = add_features(sample_history(), spike_threshold=150)
    row = featured.iloc[500]
    assert row["residual_demand_mw"] == row["demand_mw"] - row["wind_mw"]
    assert 0 < row["wind_share"] < 1


def test_lag_features_use_only_the_past():
    history = sample_history()
    featured = add_features(history, spike_threshold=150)
    # demand_lag_1d at t must equal demand 48 periods earlier, never current.
    assert featured["demand_lag_1d"].iloc[200] == history["demand_mw"].iloc[152]
    assert featured["price_lag_7d"].iloc[500] == history["system_price_gbp_mwh"].iloc[164]


def test_heating_degree():
    history = sample_history()
    history.loc[400, "temperature_c"] = 5.5
    featured = add_features(history, spike_threshold=150)
    assert featured["heating_degree"].iloc[400] == 10.0
    assert featured["cooling_degree"].iloc[400] == 0.0


def test_future_frame_has_complete_features():
    history = sample_history()
    last = history["timestamp_utc"].max()
    weather = pd.DataFrame({
        "timestamp_utc": pd.date_range(last, periods=100, freq="30min", tz="UTC"),
        "temperature_c": 8.0, "wind_speed_kmh": 20.0,
    })
    future = future_frame(history, weather, spike_threshold=150, periods=48)
    assert len(future) == 48
    assert future[FEATURES].notna().all().all()
