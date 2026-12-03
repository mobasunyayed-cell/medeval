"""Statistics beyond a single accuracy number: multiple comparisons, effect sizes, power.

Everything here uses only the standard library, so ``medeval`` keeps no runtime dependencies.
The test suite checks these functions against scipy and statsmodels.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import NormalDist

_NORMAL = NormalDist()


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjustment for several p-values (controls the family-wise error rate).

    Comparing many models pairwise multiplies the chance of a false positive. Holm is never
    less powerful than Bonferroni and makes no independence assumption. The adjusted values
    are returned in the order of the input and compared against the usual 0.05.
    """
    m = len(p_values)
    for p in p_values:
        if not 0.0 <= p <= 1.0:
            raise ValueError("p-values must be between 0 and 1")
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h: effect size for the difference between two proportions.

    Roughly 0.2 is small, 0.5 medium and 0.8 large (Cohen's conventions, not laws).
    """
    for p in (p1, p2):
        if not 0.0 <= p <= 1.0:
            raise ValueError("proportions must be between 0 and 1")
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def paired_difference_interval(
    a: Sequence[bool],
    b: Sequence[bool],
    confidence: float = 0.95,
    resamples: int = 5000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Accuracy of A minus accuracy of B on the same questions, with a bootstrap interval.

    Questions are resampled in pairs, so the interval respects that both models saw the same
    questions. Returns ``(difference, low, high)``. Deterministic for a given seed.
    """
    if len(a) != len(b):
        raise ValueError("both models must be scored on the same questions")
    if not a:
        raise ValueError("need at least one question")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    n = len(a)
    deltas = [int(x) - int(y) for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(resamples))
    tail = (1.0 - confidence) / 2.0
    low = draws[int(tail * resamples)]
    high = draws[min(resamples - 1, int((1.0 - tail) * resamples))]
    return sum(deltas) / n, low, high


def _binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )
    return math.exp(log)


def _check_rates(p_a_only: float, p_b_only: float) -> None:
    if p_a_only < 0 or p_b_only < 0 or p_a_only + p_b_only > 1:
        raise ValueError("p_a_only and p_b_only must be non-negative and sum to at most 1")


def mcnemar_power(n: int, p_a_only: float, p_b_only: float, alpha: float = 0.05) -> float:
    """Exact power of the two-sided McNemar test.

    ``n`` is the number of shared questions, ``p_a_only`` and ``p_b_only`` the fractions
    only A or only B gets right. The accuracy difference is ``p_a_only - p_b_only``. The
    calculation conditions on the number of disagreements, exactly as the test does.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    _check_rates(p_a_only, p_b_only)
    disagree = p_a_only + p_b_only
    if disagree == 0:
        return 0.0
    q = p_a_only / disagree
    power = 0.0
    for d in range(1, n + 1):
        weight = _binom_pmf(d, n, disagree)
        if weight < 1e-15:
            continue
        # Largest x such that the exact two-sided p-value for x of d is still <= alpha.
        cumulative = 0.0
        critical = -1
        for x in range(d // 2 + 1):
            cumulative += _binom_pmf(x, d, 0.5)
            if min(1.0, 2 * cumulative) <= alpha:
                critical = x
            else:
                break
        if critical < 0:
            continue
        reject = sum(_binom_pmf(x, d, q) for x in range(critical + 1))
        reject += sum(_binom_pmf(x, d, q) for x in range(d - critical, d + 1))
        power += weight * min(1.0, reject)
    return min(1.0, power)


def mcnemar_sample_size(
    difference: float, disagreement: float, power: float = 0.8, alpha: float = 0.05
) -> int:
    """Questions needed to detect an accuracy difference with the McNemar test.

    ``difference`` is the accuracy gap you care about (0.05 means five points) and
    ``disagreement`` is the fraction of questions on which the two models are expected to
    differ at all. Uses the normal approximation of Connor (1987), so treat the result as a
    planning figure, then confirm it with :func:`mcnemar_power`.
    """
    d = abs(difference)
    if not 0.0 < d <= disagreement <= 1.0:
        raise ValueError("need 0 < |difference| <= disagreement <= 1")
    if not (0.0 < power < 1.0 and 0.0 < alpha < 1.0):
        raise ValueError("power and alpha must be between 0 and 1")
    z_alpha = _NORMAL.inv_cdf(1 - alpha / 2)
    z_beta = _NORMAL.inv_cdf(power)
    n = (z_alpha * math.sqrt(disagreement) + z_beta * math.sqrt(disagreement - d * d)) ** 2 / (
        d * d
    )
    return math.ceil(n)


def minimum_detectable_difference(
    n: int, disagreement: float, power: float = 0.8, alpha: float = 0.05
) -> float | None:
    """Smallest accuracy gap this many questions can detect (normal approximation).

    Returns None when even the largest possible gap, given ``disagreement``, is too small
    to detect with ``n`` questions. A big number here means "this test set cannot separate
    these two models", which is the honest message for a small benchmark.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0.0 < disagreement <= 1.0:
        raise ValueError("disagreement must be in (0, 1]")
    if mcnemar_sample_size(disagreement, disagreement, power, alpha) > n:
        return None
    low, high = 1e-9, disagreement
    for _ in range(60):
        mid = (low + high) / 2
        if mcnemar_sample_size(mid, disagreement, power, alpha) > n:
            low = mid
        else:
            high = mid
    return high
