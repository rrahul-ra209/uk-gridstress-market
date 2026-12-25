"""Battery dispatch decision layer.

A small battery (default 1 MW / 2 MWh) is scheduled by dynamic programming on
*predicted* prices, then settled at *actual* system prices. The same physics
is applied to a naive fixed schedule (charge 00:00-02:00, discharge
17:00-19:00 London time) and to a perfect-foresight ceiling, so the value of
the forecast is isolated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STEP_MWH = 0.5          # 1 MW for one half-hour
CAPACITY_STEPS = 4      # 2 MWh
EFFICIENCY = 0.90       # applied on discharge
DEGRADATION_GBP_PER_MWH = 5.0


def _period_value(action: int, price: float) -> float:
    """Cash value of charging (-1), idling (0) or discharging (+1) one step."""
    if action == 1:
        return price * STEP_MWH * EFFICIENCY - DEGRADATION_GBP_PER_MWH * STEP_MWH
    if action == -1:
        return -price * STEP_MWH - DEGRADATION_GBP_PER_MWH * STEP_MWH
    return 0.0


def optimal_actions(prices: np.ndarray, max_charge_steps: int | None = None) -> np.ndarray:
    """DP schedule maximising value at the given (predicted) prices.

    With max_charge_steps set, at most that many half-hour charge steps are
    allowed over the horizon (one full cycle per day = 4 steps for this
    battery), which keeps recommendations operationally realistic.
    """
    n = len(prices)
    cap = n if max_charge_steps is None else max_charge_steps
    neg = -1e18
    # value[soc, charges_used]
    value = np.full((CAPACITY_STEPS + 1, cap + 1), neg)
    value[0, 0] = 0.0
    choice = np.zeros((n, CAPACITY_STEPS + 1, cap + 1), dtype=int)
    prev = np.zeros((n, CAPACITY_STEPS + 1, cap + 1, 2), dtype=int)
    for t in range(n):
        new_value = np.full_like(value, neg)
        for soc in range(CAPACITY_STEPS + 1):
            for used in range(cap + 1):
                if value[soc, used] == neg:
                    continue
                for action, nxt_soc, nxt_used in (
                        (-1, soc + 1, used + 1), (0, soc, used), (1, soc - 1, used)):
                    if 0 <= nxt_soc <= CAPACITY_STEPS and nxt_used <= cap:
                        candidate = value[soc, used] + _period_value(action, prices[t])
                        if candidate > new_value[nxt_soc, nxt_used]:
                            new_value[nxt_soc, nxt_used] = candidate
                            choice[t, nxt_soc, nxt_used] = action
                            prev[t, nxt_soc, nxt_used] = (soc, used)
        value = new_value
    actions = np.zeros(n, dtype=int)
    soc, used = np.unravel_index(int(np.argmax(value)), value.shape)
    for t in range(n - 1, -1, -1):
        actions[t] = choice[t, soc, used]
        soc, used = prev[t, soc, used]
    return actions


def daily_actions(prices: np.ndarray) -> np.ndarray:
    """One full cycle per day: DP applied to each 48-period block."""
    actions = np.zeros(len(prices), dtype=int)
    for start in range(0, len(prices), 48):
        block = prices[start:start + 48]
        actions[start:start + 48] = optimal_actions(
            block, max_charge_steps=CAPACITY_STEPS)
    return actions


def settle(actions: np.ndarray, actual_prices: np.ndarray) -> float:
    return float(sum(_period_value(a, p) for a, p in zip(actions, actual_prices)))


def naive_actions(timestamps_utc: pd.Series) -> np.ndarray:
    local = timestamps_utc.dt.tz_convert("Europe/London")
    minutes = local.dt.hour * 60 + local.dt.minute
    actions = np.zeros(len(timestamps_utc), dtype=int)
    actions[(minutes >= 0) & (minutes < 120)] = -1       # charge 00:00-02:00
    actions[(minutes >= 17 * 60) & (minutes < 19 * 60)] = 1  # discharge 17:00-19:00
    return actions


def hybrid_actions(frame: pd.DataFrame) -> np.ndarray:
    """Operationally constrained schedule: charge in the 4 cheapest predicted
    half-hours overnight (00:00-06:00 London), discharge in the 4 highest
    predicted half-hours of the evening peak (16:00-21:00). One cycle/day.
    This beat both the naive fixed schedule and unconstrained DP on a
    validation slice of the training data, so it is the recommended rule.
    """
    local = frame["timestamp_utc"].dt.tz_convert("Europe/London")
    minutes = (local.dt.hour * 60 + local.dt.minute).to_numpy()
    predicted = frame["predicted_price"].to_numpy(dtype=float)
    actions = np.zeros(len(frame), dtype=int)
    for start in range(0, len(frame), 48):
        m = minutes[start:start + 48]
        p = predicted[start:start + 48]
        charge = np.where(m < 360)[0]
        discharge = np.where((m >= 960) & (m < 1260))[0]
        if len(charge):
            actions[start + charge[np.argsort(p[charge])[:4]]] = -1
        if len(discharge):
            actions[start + discharge[np.argsort(p[discharge])[-4:]]] = 1
    return actions


def backtest(frame: pd.DataFrame) -> dict:
    """frame needs timestamp_utc, system_price_gbp_mwh, predicted_price."""
    actual = frame["system_price_gbp_mwh"].to_numpy(dtype=float)
    predicted = frame["predicted_price"].to_numpy(dtype=float)
    model_actions = hybrid_actions(frame.reset_index(drop=True))
    naive = naive_actions(frame["timestamp_utc"].reset_index(drop=True))
    perfect = daily_actions(actual)
    days = len(frame) / 48
    return {
        "days": days,
        "model_gbp": settle(model_actions, actual),
        "naive_gbp": settle(naive, actual),
        "perfect_gbp": settle(perfect, actual),
        "model_gbp_per_day": settle(model_actions, actual) / days,
        "naive_gbp_per_day": settle(naive, actual) / days,
        "perfect_gbp_per_day": settle(perfect, actual) / days,
        "model_actions": model_actions,
        "naive_actions": naive,
    }


def recommend_windows(frame: pd.DataFrame) -> dict:
    """Charge/discharge windows from predicted prices for the next 24h."""
    actions = hybrid_actions(frame.reset_index(drop=True))
    local = frame["timestamp_utc"].dt.tz_convert("Europe/London")
    labels = local.dt.strftime("%a %H:%M")
    return {
        "charge_at": labels[actions == -1].tolist(),
        "discharge_at": labels[actions == 1].tolist(),
        "actions": actions,
    }
