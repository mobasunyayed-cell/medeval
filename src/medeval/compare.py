"""Paired comparison of two runs on the same questions."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

from medeval.runner import Run
from medeval.stats import (
    cohens_h,
    holm_adjust,
    minimum_detectable_difference,
    paired_difference_interval,
)


class CompareError(ValueError):
    """Raised when two runs cannot be compared."""


@dataclass(frozen=True)
class Comparison:
    shared: int
    both_correct: int
    both_wrong: int
    a_only: int
    b_only: int
    accuracy_a: float
    accuracy_b: float
    p_value: float
    difference: float = 0.0
    diff_low: float = 0.0
    diff_high: float = 0.0
    effect_size_h: float = 0.0
    min_detectable_difference: float | None = None


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar test.

    Only questions where the models disagree carry information. Under the null hypothesis
    each disagreement is a fair coin flip, so the p-value is a binomial tail.
    """
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(a_only, b_only) + 1)) / (1 << n)
    return min(1.0, 2 * tail)


def paired_compare(a: Run, b: Run) -> Comparison:
    a_by_id = {r.question_id: r for r in a.results}
    b_by_id = {r.question_id: r for r in b.results}
    shared = sorted(set(a_by_id) & set(b_by_id))
    if not shared:
        raise CompareError("the two runs share no question ids")

    both_correct = both_wrong = a_only = b_only = 0
    a_outcomes: list[bool] = []
    b_outcomes: list[bool] = []
    for qid in shared:
        a_ok, b_ok = a_by_id[qid].correct, b_by_id[qid].correct
        a_outcomes.append(a_ok)
        b_outcomes.append(b_ok)
        if a_ok and b_ok:
            both_correct += 1
        elif a_ok:
            a_only += 1
        elif b_ok:
            b_only += 1
        else:
            both_wrong += 1

    n = len(shared)
    acc_a = (both_correct + a_only) / n
    acc_b = (both_correct + b_only) / n
    difference, diff_low, diff_high = paired_difference_interval(a_outcomes, b_outcomes)
    disagreement = (a_only + b_only) / n
    return Comparison(
        shared=n,
        both_correct=both_correct,
        both_wrong=both_wrong,
        a_only=a_only,
        b_only=b_only,
        accuracy_a=acc_a,
        accuracy_b=acc_b,
        p_value=mcnemar_exact(a_only, b_only),
        difference=difference,
        diff_low=diff_low,
        diff_high=diff_high,
        effect_size_h=cohens_h(acc_a, acc_b),
        min_detectable_difference=(
            minimum_detectable_difference(n, disagreement) if disagreement > 0 else None
        ),
    )


@dataclass(frozen=True)
class PairResult:
    """One pairwise comparison inside a family, with a multiplicity-adjusted p-value."""

    a: str
    b: str
    comparison: Comparison
    p_adjusted: float


def compare_all(runs: list[Run]) -> list[PairResult]:
    """Compare every pair of runs and adjust the p-values with Holm's method.

    With k models there are k(k-1)/2 pairs, and testing each at 0.05 inflates the chance of a
    false positive. The adjusted p-value is the one to compare against 0.05.
    """
    if len(runs) < 3:
        raise CompareError("compare-all needs at least three runs (use compare for two)")
    names = [run.model for run in runs]
    if len(set(names)) != len(names):
        raise CompareError("the runs must come from different models (duplicate model names)")
    pairs = [(i, j) for i in range(len(runs)) for j in range(i + 1, len(runs))]
    comparisons = [paired_compare(runs[i], runs[j]) for i, j in pairs]
    adjusted = holm_adjust([c.p_value for c in comparisons])
    return [
        PairResult(runs[i].model, runs[j].model, c, p)
        for (i, j), c, p in zip(pairs, comparisons, adjusted, strict=True)
    ]
