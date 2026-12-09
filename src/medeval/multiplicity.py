"""Corrections for running many comparisons at once.

Comparing several models, or one model under several conditions, produces many p-values. At the
0.05 level about one in twenty comparisons between identical models looks "significant" by
chance, so the raw p-values have to be adjusted before anything is reported as a finding.
"""

from __future__ import annotations

from collections.abc import Sequence


def _check(pvalues: Sequence[float]) -> None:
    for p in pvalues:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p-values must be between 0 and 1, got {p!r}")


def benjamini_hochberg(pvalues: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (q-values) that control the false discovery rate.

    Rejecting every comparison whose adjusted value is at most ``q`` keeps the expected share of
    false discoveries among the rejections at or below ``q`` when the tests are independent or
    positively dependent. The result is in the same order as the input.
    """
    _check(pvalues)
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank in range(m, 0, -1):
        index = order[rank - 1]
        running_min = min(running_min, pvalues[index] * m / rank)
        adjusted[index] = running_min
    return adjusted


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values that control the family-wise error rate.

    Stricter than Benjamini-Hochberg and valid under any dependence. Use it when even a single
    false positive among the comparisons would be a problem. The result keeps the input order.
    """
    _check(pvalues)
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for position, index in enumerate(order):
        running_max = max(running_max, min(1.0, pvalues[index] * (m - position)))
        adjusted[index] = running_max
    return adjusted
