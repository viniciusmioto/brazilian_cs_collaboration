"""Statistics shared by the analyses. Each function is tested on a known answer."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata

Z_95 = 1.959964


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """95% interval of a share. Unlike the usual formula, it is valid near 0 and 1."""
    if total == 0:
        return (float("nan"), float("nan"))
    share, z2 = successes / total, Z_95**2
    center = (share + z2 / (2 * total)) / (1 + z2 / total)
    margin = np.sqrt(share * (1 - share) / total + z2 / (4 * total**2))
    margin *= Z_95 / (1 + z2 / total)
    return (float(center - margin), float(center + margin))


def bootstrap_interval(
    values: np.ndarray, statistic: Callable, repetitions: int, seed: int
) -> tuple[float, float]:
    """95% percentile interval. `statistic` receives an array and `axis`."""
    values = np.asarray(values)
    generator = np.random.default_rng(seed)
    results = [
        statistic(generator.choice(values, size=len(values)), axis=0) for _ in range(repetitions)
    ]
    low, high = np.percentile(results, [2.5, 97.5])
    return (float(low), float(high))


def probability_higher(first: np.ndarray, second: np.ndarray) -> float:
    """Chance that a random value of `first` is above one of `second`.

    Ties count half, so 0.5 means no difference. It uses ranks only: a few
    extremely cited papers cannot change it, as they change a mean.
    """
    ranks = rankdata(np.concatenate([first, second]))
    above = ranks[: len(first)].sum() - len(first) * (len(first) + 1) / 2
    return float(above / (len(first) * len(second)))


def standardized_rate(
    data: pd.DataFrame, outcome: str, period: str, composition: list[str]
) -> pd.Series:
    """Rate of each period if every period had the same composition.

    Each group in `composition` receives its weight in the whole data. When a
    group is absent from a period, the other weights are scaled up.
    """
    weights = data.groupby(composition).size() / len(data)
    rates = data.groupby([period, *composition])[outcome].mean().unstack(period)
    aligned = rates.notna().mul(weights, axis=0)
    return rates.mul(weights, axis=0).sum() / aligned.sum()
