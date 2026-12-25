"""Intervals: paired bootstrap over jobs, cluster bootstrap over model variants, Wilson intervals for shares."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm


def paired_boot(ea: np.ndarray, eb: np.ndarray, n_boot=1000, seed=0, stat=np.mean):
    """Difference stat(ea) - stat(eb) of two paired error vectors, and its 95 % percentile interval (resampling jobs)."""
    ea, eb = np.asarray(ea, float), np.asarray(eb, float)
    idx = np.random.default_rng(seed).integers(0, len(ea), size=(n_boot, len(ea)))
    d = stat(ea[idx], axis=1) - stat(eb[idx], axis=1)
    return float(stat(ea) - stat(eb)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cluster_boot(ea, eb, groups, n_boot=2000, seed=0):
    """Same difference of mean absolute errors, resampling whole clusters (model variants), because jobs of one
    variant come from one training campaign and their errors are correlated."""
    ea, eb, groups = np.asarray(ea, float), np.asarray(eb, float), np.asarray(groups)
    labels = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in labels]
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(labels), len(labels))])
        d[b] = ea[pick].mean() - eb[pick].mean()
    return float(ea.mean() - eb.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def wilson(successes: float, n: int, z: float = 1.959963984540054):
    if n == 0:
        return np.nan, np.nan
    p = successes / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def mix_test(sub: pd.Series, full: pd.Series):
    """Chi-square test that a subset's category mix equals the rest of the population."""
    cats = sorted(set(full))
    a = sub.value_counts().reindex(cats, fill_value=0)
    b = full.value_counts().reindex(cats, fill_value=0) - a
    keep = (a + b) > 0
    chi2, p, dof, _ = chi2_contingency(np.vstack([a[keep], b[keep]]))
    return float(chi2), float(p), int(dof)
