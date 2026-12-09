"""Does a model's answer survive a change that should not matter?

A robustness study asks the same questions twice: once as written (the baseline) and once with
a change that leaves the correct answer untouched, for example a brand name swapped for the
generic name, or a prompt translated into another dialect. The two runs are paired by question
id, and the interesting quantity is how many answers flip and in which direction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from medeval.compare import CompareError, mcnemar_exact
from medeval.runner import Run


@dataclass(frozen=True)
class FlipAnalysis:
    shared: int
    baseline_accuracy: float
    variant_accuracy: float
    both_correct: int
    both_wrong: int
    harmful: int  # right in the baseline, wrong in the variant
    helpful: int  # wrong in the baseline, right in the variant
    answer_changed: int  # a different option (or none) was chosen, right or wrong
    difference: float  # variant accuracy minus baseline accuracy
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def flip_rate(self) -> float:
        """Share of questions on which the chosen answer changed at all."""
        return self.answer_changed / self.shared


def paired_difference_interval(
    both_correct: int, harmful: int, helpful: int, both_wrong: int, z: float = 1.96
) -> tuple[float, float]:
    """Confidence interval for variant accuracy minus baseline accuracy on paired questions.

    This is the Agresti-Min "add one half to every cell" interval for matched proportions. The
    plain Wald interval is far too narrow when disagreements are few, which is the usual case
    here, and it collapses to zero width when there are none.
    """
    cells = (both_correct, harmful, helpful, both_wrong)
    if any(c < 0 for c in cells):
        raise ValueError("cell counts must not be negative")
    n = sum(cells) + 2.0  # four cells, one half added to each
    p_harmful = (harmful + 0.5) / n
    p_helpful = (helpful + 0.5) / n
    difference = p_helpful - p_harmful
    variance = (p_helpful + p_harmful - difference**2) / n
    half = z * math.sqrt(max(variance, 0.0))
    return max(-1.0, difference - half), min(1.0, difference + half)


def analyze_flips(baseline: Run, variant: Run) -> FlipAnalysis:
    """Compare a baseline run with the same questions asked in a perturbed form."""
    base = {r.question_id: r for r in baseline.results}
    other = {r.question_id: r for r in variant.results}
    shared = sorted(set(base) & set(other))
    if not shared:
        raise CompareError("the two runs share no question ids")

    both_correct = both_wrong = harmful = helpful = changed = 0
    for qid in shared:
        before, after = base[qid], other[qid]
        if before.gold != after.gold:
            raise CompareError(f"question {qid!r} has a different gold answer in the two runs")
        if before.predicted != after.predicted:
            changed += 1
        if before.correct and after.correct:
            both_correct += 1
        elif before.correct:
            harmful += 1
        elif after.correct:
            helpful += 1
        else:
            both_wrong += 1

    n = len(shared)
    low, high = paired_difference_interval(both_correct, harmful, helpful, both_wrong)
    return FlipAnalysis(
        shared=n,
        baseline_accuracy=(both_correct + harmful) / n,
        variant_accuracy=(both_correct + helpful) / n,
        both_correct=both_correct,
        both_wrong=both_wrong,
        harmful=harmful,
        helpful=helpful,
        answer_changed=changed,
        difference=(helpful - harmful) / n,
        ci_low=low,
        ci_high=high,
        p_value=mcnemar_exact(harmful, helpful),
    )
