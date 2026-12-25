"""Spike-risk classifier + price regressor with chronological evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (average_precision_score, mean_absolute_error,
                             precision_score, recall_score, roc_auc_score)

from .features import FEATURES

HOLDOUT_DAYS = 28


def train_and_evaluate(featured: pd.DataFrame) -> dict:
    """Chronological split: last HOLDOUT_DAYS are the untouched test set.

    The spike threshold is the 90th percentile of system price on the
    training portion only.
    """
    data = featured.dropna(subset=FEATURES + ["system_price_gbp_mwh"]).reset_index(drop=True)
    split = len(data) - HOLDOUT_DAYS * 48
    train, test = data.iloc[:split].copy(), data.iloc[split:].copy()
    threshold = float(train["system_price_gbp_mwh"].quantile(0.90))
    for frame in (train, test):
        frame["is_spike"] = (frame["system_price_gbp_mwh"] >= threshold).astype(int)

    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_depth=None,
        min_samples_leaf=40, random_state=42)
    clf.fit(train[FEATURES], train["is_spike"])
    test["spike_probability"] = clf.predict_proba(test[FEATURES])[:, 1]

    reg = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.06, min_samples_leaf=40, random_state=42)
    reg.fit(train[FEATURES], train["system_price_gbp_mwh"])
    test["predicted_price"] = reg.predict(test[FEATURES])

    # Naive baselines: "spike if it spiked at this time last week" scored as a
    # probability (smoothed), and last week's price as the price forecast.
    base_rate = train["is_spike"].mean()
    naive_prob = np.where(test["spike_lag_7d"] == 1, 0.5, base_rate)
    flagged = test["spike_probability"] >= 0.5
    top_k = test.nlargest(int(0.10 * len(test)), "spike_probability")

    metrics = {
        "spike_threshold_gbp_mwh": threshold,
        "train_rows": len(train), "test_rows": len(test),
        "train_start": str(train["timestamp_utc"].min()),
        "train_end": str(train["timestamp_utc"].max()),
        "test_start": str(test["timestamp_utc"].min()),
        "test_end": str(test["timestamp_utc"].max()),
        "test_spike_rate": float(test["is_spike"].mean()),
        "model_auc": float(roc_auc_score(test["is_spike"], test["spike_probability"])),
        "baseline_auc": float(roc_auc_score(test["is_spike"], naive_prob)),
        "model_pr_auc": float(average_precision_score(
            test["is_spike"], test["spike_probability"])),
        "baseline_pr_auc": float(average_precision_score(test["is_spike"], naive_prob)),
        "precision_at_0_5": float(precision_score(
            test["is_spike"], flagged, zero_division=0)),
        "recall_at_0_5": float(recall_score(test["is_spike"], flagged, zero_division=0)),
        "precision_top_10pct_flagged": float(top_k["is_spike"].mean()),
        "price_mae_model": float(mean_absolute_error(
            test["system_price_gbp_mwh"], test["predicted_price"])),
        "price_mae_naive_last_week": float(mean_absolute_error(
            test["system_price_gbp_mwh"], test["price_lag_7d"])),
        "price_rmse_model": float(np.sqrt(np.mean(
            (test["system_price_gbp_mwh"] - test["predicted_price"]) ** 2))),
        "price_rmse_naive_last_week": float(np.sqrt(np.mean(
            (test["system_price_gbp_mwh"] - test["price_lag_7d"]) ** 2))),
    }
    return {"classifier": clf, "regressor": reg, "threshold": threshold,
            "train": train, "test": test, "metrics": metrics}
