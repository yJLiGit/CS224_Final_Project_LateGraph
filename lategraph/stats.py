"""Summaries over runs: bootstrap intervals of a mean and aggregates over random seeds."""
import numpy as np


def bootstrap_mean_ci(x, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """The mean of ``x`` with its percentile-bootstrap interval at level ``1 - alpha``, as ``(mean, low, high)``.

    Each of the ``n_boot`` resamples picks ``len(x)`` values of ``x`` with replacement from a generator seeded with
    ``seed``, so the interval is the same on every call."""
    values = np.asarray(x, dtype=np.float64)
    draws = np.random.default_rng(seed).integers(0, len(values), (n_boot, len(values)))
    resampled = values[draws].mean(1)
    low, high = np.quantile(resampled, alpha / 2), np.quantile(resampled, 1 - alpha / 2)
    return float(values.mean()), float(low), float(high)


def paired_diff_ci(a, b, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Bootstrap interval of the mean of the paired differences ``a - b`` (for instance, the per-query reciprocal
    ranks of two methods)."""
    difference = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return bootstrap_mean_ci(difference, n_boot, seed, alpha)


def seed_summary(values):
    """Summary over seeds: the mean, the sample standard deviation (0 for one seed), the number of seeds and the
    values."""
    v = np.asarray(values, dtype=np.float64)
    spread = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return dict(mean=float(v.mean()), std=spread, n=int(len(v)), values=[float(item) for item in v])


def t_interval(values, alpha: float = 0.05):
    """Student-t interval over seeds, as ``(mean, low, high)``. The t quantile matters when there are few seeds; a
    single value gives NaN bounds."""
    from scipy import stats
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return float(v.mean()), float("nan"), float("nan")
    half_width = stats.t.ppf(1 - alpha / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean() - half_width), float(v.mean() + half_width)
