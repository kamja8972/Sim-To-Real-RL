"""Feature-level drift diagnostics (Phase B2): PSI + CUSUM.

The 4c-5 gate used a single signal (holdout MAE ratio vs the promotion
baseline). B2 adds per-feature statistical drift detection over the fill
feature matrix:
  - PSI (Population Stability Index): distribution shift between a reference
    window and the newest fills, binned on reference quantiles. Verdict bands:
    stable < 0.1, moderate < 0.25, shifted >= 0.25.
  - CUSUM: one-sided standardized sequential mean-shift detector against the
    reference mean/std; breach when the running score exceeds `h`.
"""
from __future__ import annotations

import numpy as np

# Canonical exec-model feature order (execmodel.model.features_at_fill)
FEATURE_NAMES = ["qty_over_adv", "log1p_qty", "ret5", "ret20", "vratio",
                 "spread_bp", "vol_mult", "slip_ticks"]

MIN_REF_ROWS = 16
MIN_CUR_ROWS = 8
PSI_STABLE = 0.1
PSI_SHIFTED = 0.25


def _finite(x: np.ndarray) -> np.ndarray:
    return x[np.isfinite(x)]


def psi(ref, cur, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index between reference and current samples.

    Bins come from reference quantiles (a constant reference collapses to a
    2-bin split). Empty bins are smoothed with `eps` (standard credit-risk
    convention). Fewer than MIN_REF_ROWS/MIN_CUR_ROWS finite samples -> 0.0
    (insufficient evidence, no signal).
    """
    ref = _finite(np.asarray(ref, dtype=np.float64))
    cur = _finite(np.asarray(cur, dtype=np.float64))
    if ref.size < MIN_REF_ROWS or cur.size < MIN_CUR_ROWS:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 2:
        # constant reference -> 2-bin split (3 edges -> 2 bins): x < v vs x >= v
        edges = np.array([edges[0] - 1e-12, edges[0], edges[0] + 1e-12])
    ref_pct = _bin_pct(ref, edges, eps)
    cur_pct = _bin_pct(cur, edges, eps)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _bin_pct(x: np.ndarray, edges: np.ndarray, eps: float) -> np.ndarray:
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1,
                  0, edges.size - 2)
    counts = np.bincount(idx, minlength=edges.size - 1).astype(np.float64)
    p = counts / max(1.0, counts.sum())
    return np.clip(p, eps, None)


def cusum(x, mu: float | None = None, sigma: float | None = None,
          k: float = 0.5, h: float = 5.0) -> tuple[float, int]:
    """One-sided standardized CUSUM. Returns (max_score, first_breach_idx|-1).

    S_t = max(0, S_{t-1} + (x_t - mu) / sigma - k); breach when S_t > h.
    """
    x = _finite(np.asarray(x, dtype=np.float64))
    if x.size < MIN_CUR_ROWS:
        return 0.0, -1
    if mu is None:
        mu = float(np.mean(x))
    if sigma is None or sigma < 1e-12:
        sigma = 1.0
    s = 0.0
    smax = 0.0
    breach = -1
    for i, xi in enumerate(x):
        s = max(0.0, s + (float(xi) - mu) / sigma - k)
        if s > smax:
            smax = s
        if breach < 0 and s > h:
            breach = i
    return smax, breach


def feature_diagnostics(X_ref, X_cur, feature_names=None, psi_bins: int = 10,
                        cusum_k: float = 0.5, cusum_h: float = 5.0) -> list[dict]:
    """Per-feature PSI + CUSUM between two feature windows.

    Returns one dict per feature: {feature, psi, verdict, cusum_max,
    cusum_breach_idx, cusum_shifted}. Empty list when there is not enough data
    on either side (MIN_REF_ROWS / MIN_CUR_ROWS) or the widths disagree.
    """
    X_ref = np.asarray(X_ref, dtype=np.float64)
    X_cur = np.asarray(X_cur, dtype=np.float64)
    if (X_ref.ndim != 2 or X_cur.ndim != 2
            or X_ref.shape[0] < MIN_REF_ROWS or X_cur.shape[0] < MIN_CUR_ROWS
            or X_ref.shape[1] != X_cur.shape[1]):
        return []
    n_feat = X_ref.shape[1]
    if feature_names is None:
        feature_names = (list(FEATURE_NAMES) if n_feat == len(FEATURE_NAMES)
                         else [f"f{i}" for i in range(n_feat)])
    elif len(feature_names) != n_feat:
        feature_names = [f"f{i}" for i in range(n_feat)]
    rows = []
    for i in range(n_feat):
        p = psi(X_ref[:, i], X_cur[:, i], bins=psi_bins)
        mu = float(np.mean(_finite(X_ref[:, i])))
        sd = float(np.std(_finite(X_ref[:, i])))
        score, breach = cusum(X_cur[:, i], mu=mu, sigma=sd,
                              k=cusum_k, h=cusum_h)
        if p < PSI_STABLE:
            verdict = "stable"
        elif p < PSI_SHIFTED:
            verdict = "moderate"
        else:
            verdict = "shifted"
        rows.append({"feature": str(feature_names[i]), "psi": p,
                     "verdict": verdict, "cusum_max": score,
                     "cusum_breach_idx": breach, "cusum_shifted": breach >= 0})
    return rows


def summarize(rows: list[dict]) -> dict:
    """Aggregate diagnostics -> psi_max, shifted/cusum feature names, any_shift."""
    if not rows:
        return {"psi_max": 0.0, "shifted_features": [], "cusum_features": [],
                "any_shift": False}
    shifted = [r["feature"] for r in rows if r["verdict"] == "shifted"]
    cus = [r["feature"] for r in rows if r["cusum_shifted"]]
    return {"psi_max": max(r["psi"] for r in rows),
            "shifted_features": shifted, "cusum_features": cus,
            "any_shift": bool(shifted or cus)}
