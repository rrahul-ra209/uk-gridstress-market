import numpy as np
import pandas as pd

from gridstress.decision import naive_actions, optimal_actions, settle


def test_dp_charges_cheap_and_discharges_expensive():
    prices = np.array([10.0] * 4 + [50.0] * 40 + [200.0] * 4)
    actions = optimal_actions(prices)
    assert (actions[:4] == -1).all()
    assert (actions[-4:] == 1).all()
    assert settle(actions, prices) > 0


def test_dp_never_exceeds_capacity():
    rng = np.random.default_rng(3)
    prices = rng.uniform(0, 300, 48 * 7)
    actions = optimal_actions(prices)
    soc = np.cumsum(-actions)  # charge (-1) adds one step
    assert soc.min() >= 0 and soc.max() <= 4


def test_naive_schedule_windows():
    ts = pd.Series(pd.date_range("2026-12-01", periods=48, freq="30min", tz="UTC"))
    actions = naive_actions(ts)
    assert (actions[:4] == -1).all()          # 00:00-02:00 GMT = London in winter
    assert (actions[34:38] == 1).all()        # 17:00-19:00
    assert actions.sum() == 0


def test_hybrid_windows_respect_operating_hours():
    from gridstress.decision import hybrid_actions
    ts = pd.date_range("2026-12-01", periods=48, freq="30min", tz="UTC")
    frame = pd.DataFrame({"timestamp_utc": ts,
                          "predicted_price": np.arange(48, dtype=float)})
    actions = hybrid_actions(frame)
    assert (actions[:4] == -1).all() and actions.sum() == 0
    assert set(np.where(actions == 1)[0]) == {38, 39, 40, 41}  # 19:00-21:00, highest prices
