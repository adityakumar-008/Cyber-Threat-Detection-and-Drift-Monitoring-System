"""
drift_monitor.py
----------------
Statistical data-drift detection between a reference dataset and
current (live/batch) traffic, using the Population Stability Index
(PSI) — the same technique described in the project report (Section
4.1 / 4.4), independent of any external drift-monitoring service.

PSI interpretation (industry-standard thresholds):
    PSI < 0.1              -> no significant drift
    0.1 <= PSI < 0.25       -> moderate drift (worth monitoring)
    PSI >= 0.25             -> significant drift (retraining recommended)
"""
import numpy as np
import pandas as pd

NUMERIC_FEATURES = ["duration", "packet_count", "byte_count"]
PSI_WARN = 0.1
PSI_CRITICAL = 0.25


def _psi_for_feature(reference: np.ndarray, current: np.ndarray, buckets=10) -> float:
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    # bucket edges from the reference distribution (quantile-based)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, buckets + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def check_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                 features=None, warn=PSI_WARN, critical=PSI_CRITICAL) -> dict:
    """Compute PSI for each numeric feature and summarize drift status."""
    features = features or NUMERIC_FEATURES
    scores = {}
    for feat in features:
        scores[feat] = round(_psi_for_feature(
            reference_df[feat].to_numpy(dtype=float),
            current_df[feat].to_numpy(dtype=float)
        ), 4)

    drifting = {f: s for f, s in scores.items() if s >= warn}
    if any(s >= critical for s in scores.values()):
        status = "Significant"
    elif drifting:
        status = "Moderate"
    else:
        status = "Stable"

    return {
        "feature_scores": scores,
        "drifting_features": drifting,
        "status": status,
        "drift_detected": len(drifting) > 0,
        "n_drifting": len(drifting),
        "n_features": len(features),
    }


def feature_distribution(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                          feature="byte_count", bins=12):
    """Histogram data for the reference-vs-current distribution chart.

    Real network-flow features (byte/packet counts) are extremely
    right-skewed — a handful of huge flows alongside a mass of small
    ones — so equal-width bins across the full min/max range squash
    almost everything into one bucket. Quantile-based bin edges (taken
    from the reference distribution, same approach as the PSI
    calculation above) keep each bucket meaningfully populated and the
    chart actually readable, regardless of outliers.
    """
    ref_vals = reference_df[feature].to_numpy(dtype=float)
    cur_vals = current_df[feature].to_numpy(dtype=float)

    edges = np.unique(np.quantile(ref_vals, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(ref_vals.min(), ref_vals.max(), bins + 1)
    edges[0], edges[-1] = min(ref_vals.min(), cur_vals.min()), max(ref_vals.max(), cur_vals.max())

    ref_hist, _ = np.histogram(ref_vals, bins=edges, density=True)
    cur_hist, _ = np.histogram(cur_vals, bins=edges, density=True)
    centers = ((edges[:-1] + edges[1:]) / 2).round(1).tolist()
    return {
        "feature": feature,
        "bin_centers": centers,
        "reference": ref_hist.round(6).tolist(),
        "current": cur_hist.round(6).tolist(),
    }


if __name__ == "__main__":
    ref = pd.read_csv("data/reference_dataset.csv")
    cur = pd.read_csv("data/current_dataset.csv")
    result = check_drift(ref, cur)
    print("Drift status:", result["status"])
    for feat, score in result["feature_scores"].items():
        flag = "DRIFT" if score >= PSI_WARN else "ok"
        print(f"  {feat:15s} PSI={score:.4f}  [{flag}]")
