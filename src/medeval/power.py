"""Planning a paired comparison before collecting answers.

A paired comparison (see ``compare.py``) only learns from questions where the two conditions
disagree. How many such questions to expect, and how lopsided they must be, decides whether a
study can detect a difference at all. These functions compute the exact power of the exact
McNemar test, so an under-powered design is found before any model is called.
"""

from __future__ import annotations

import math


def _log_pmf(k: int, n: int, p: float) -> float:
    """Log of the binomial probability mass, safe for very small or very large n."""
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def _critical_count(discordant: int, alpha: float) -> int:
    """Largest minority count that the exact two-sided McNemar test still rejects.

    Returns -1 when no outcome with this many discordant pairs can be significant.
    """
    cumulative = 0.0
    critical = -1
    for k in range(discordant // 2 + 1):
        cumulative += math.exp(_log_pmf(k, discordant, 0.5))
        if min(1.0, 2.0 * cumulative) <= alpha:
            critical = k
        else:
            break
    return critical


def _check_rates(p_a_only: float, p_b_only: float) -> None:
    if p_a_only < 0 or p_b_only < 0 or p_a_only + p_b_only > 1.0:
        raise ValueError("p_a_only and p_b_only must be non-negative and sum to at most 1")


def mcnemar_power(n: int, p_a_only: float, p_b_only: float, alpha: float = 0.05) -> float:
    """Exact power of the two-sided exact McNemar test.

    ``n`` is the number of paired questions. ``p_a_only`` is the expected share of questions
    only condition A gets right, and ``p_b_only`` the share only B gets right. The test is
    significant only when those two shares differ, so equal shares give the false-positive
    rate (at most ``alpha``) instead of power.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    _check_rates(p_a_only, p_b_only)

    p_discordant = p_a_only + p_b_only
    if p_discordant == 0.0:
        return 0.0
    q = p_a_only / p_discordant

    # Skip discordant counts whose probability is negligible so large n stays fast.
    mean = n * p_discordant
    spread = 10.0 * math.sqrt(max(mean * (1.0 - p_discordant), 1.0)) + 10.0
    low = max(0, int(mean - spread))
    high = min(n, int(mean + spread))

    power = 0.0
    for d in range(low, high + 1):
        weight = math.exp(_log_pmf(d, n, p_discordant))
        if weight == 0.0:
            continue
        critical = _critical_count(d, alpha)
        if critical < 0:
            continue
        reject = sum(math.exp(_log_pmf(k, d, q)) for k in range(critical + 1))
        reject += sum(math.exp(_log_pmf(k, d, q)) for k in range(d - critical, d + 1))
        power += weight * reject
    return min(1.0, power)


def required_pairs(
    p_a_only: float,
    p_b_only: float,
    power: float = 0.8,
    alpha: float = 0.05,
    max_n: int = 200_000,
) -> int:
    """Smallest number of paired questions that reaches the target power.

    Power of an exact test is not perfectly smooth in n, so after the search the next ten
    sizes are checked and the answer moves up if any of them falls back below the target.
    """
    if not 0.0 < power < 1.0:
        raise ValueError("power must be between 0 and 1")
    _check_rates(p_a_only, p_b_only)
    if p_a_only == p_b_only:
        raise ValueError("the two rates are equal, so no sample size can detect a difference")

    def enough(n: int) -> bool:
        return mcnemar_power(n, p_a_only, p_b_only, alpha) >= power

    hi = 1
    while not enough(hi):
        hi *= 2
        if hi > max_n:
            raise ValueError(f"more than {max_n} pairs would be needed")
    lo = hi // 2 + 1 if hi > 1 else 1
    while lo < hi:
        mid = (lo + hi) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid + 1

    n = lo
    while True:
        later = next((m for m in range(n + 1, n + 11) if not enough(m)), None)
        if later is None:
            return n
        n = later + 1
        while not enough(n):
            n += 1
            if n > max_n:
                raise ValueError(f"more than {max_n} pairs would be needed")


def minimum_detectable_difference(
    n: int, p_discordant: float, power: float = 0.8, alpha: float = 0.05
) -> float:
    """Smallest net accuracy difference the design can detect at the target power.

    ``p_discordant`` is the share of questions on which the two conditions are expected to
    disagree. The result is the gap ``p_a_only - p_b_only`` in absolute accuracy, between 0
    and ``p_discordant``. When even a one-sided split of all disagreements is not enough, a
    ValueError is raised: the design cannot reach the power.
    """
    if not 0.0 < p_discordant <= 1.0:
        raise ValueError("p_discordant must be in (0, 1]")
    if not 0.0 < power < 1.0:
        raise ValueError("power must be between 0 and 1")

    def reaches(share: float) -> bool:
        return mcnemar_power(n, p_discordant * share, p_discordant * (1.0 - share), alpha) >= power

    if not reaches(1.0):
        raise ValueError("this design cannot reach the requested power")
    lo, hi = 0.5, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if reaches(mid):
            hi = mid
        else:
            lo = mid
    return p_discordant * (2.0 * hi - 1.0)
