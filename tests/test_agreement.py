import math

import pytest

from medeval.agreement import cohens_kappa, interpret_kappa, run_agreement
from medeval.compare import CompareError
from medeval.runner import Result, Run


def test_perfect_chance_and_worse_than_chance():
    assert cohens_kappa(list("ABAB"), list("ABAB")) == pytest.approx(1.0)
    assert cohens_kappa(list("AABB"), list("ABAB")) == pytest.approx(0.0)
    assert cohens_kappa(list("AABB"), list("BBAA")) == pytest.approx(-1.0)


def test_textbook_example():
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no  ->  kappa = 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohens_kappa(a, b) == pytest.approx(0.4)


def test_weighted_kappa_penalises_far_misses_more():
    cats = ["1", "2", "3", "4", "5"]
    a = ["1", "2", "3", "4", "5"]
    near = ["2", "3", "4", "5", "5"]
    far = ["5", "4", "3", "2", "1"]
    near_k = cohens_kappa(a, near, cats, weights="quadratic")
    far_k = cohens_kappa(a, far, cats, weights="quadratic")
    assert near_k > far_k
    assert cohens_kappa(a, near, cats, weights="linear") < near_k  # quadratic is more lenient here


def test_undefined_when_everyone_uses_one_category():
    assert math.isnan(cohens_kappa(["A", "A"], ["A", "A"]))


def test_input_validation():
    with pytest.raises(ValueError, match="same number"):
        cohens_kappa(["A"], ["A", "B"])
    with pytest.raises(ValueError, match="at least one"):
        cohens_kappa([], [])
    with pytest.raises(ValueError, match="not in categories"):
        cohens_kappa(["A"], ["C"], categories=["A", "B"])
    with pytest.raises(ValueError, match="unique"):
        cohens_kappa(["A"], ["A"], categories=["A", "A"])


@pytest.mark.parametrize(
    "kappa, label",
    [
        (-0.1, "poor"),
        (0.1, "slight"),
        (0.3, "fair"),
        (0.5, "moderate"),
        (0.7, "substantial"),
        (0.9, "almost perfect"),
        (math.nan, "undefined"),
    ],
)
def test_interpretation(kappa, label):
    assert interpret_kappa(kappa) == label


def make_run(predictions):
    results = [
        Result(f"q{i}", "s", "d", "A", p, p == "A", "", None) for i, p in enumerate(predictions)
    ]
    return Run("m", "d", "t", results)


def test_run_agreement():
    result = run_agreement(make_run(["A", "B", None, "C"]), make_run(["A", "B", None, "D"]))
    assert result.shared == 4
    assert result.percent_agreement == pytest.approx(0.75)
    assert 0.5 < result.kappa < 1.0


def test_run_agreement_needs_overlap():
    other = Run("m", "d", "t", [Result("zzz", "s", "d", "A", "A", True, "", None)])
    with pytest.raises(CompareError):
        run_agreement(make_run(["A"]), other)


def test_gwet_ac1_perfect_and_undefined_cases():
    from medeval.agreement import gwet_ac1

    assert gwet_ac1(list("ABAB"), list("ABAB")) == pytest.approx(1.0)
    assert math.isnan(gwet_ac1(["A", "A"], ["A", "A"]))
    with pytest.raises(ValueError):
        gwet_ac1(["A"], ["A", "B"])


def test_gwet_ac1_resists_the_kappa_paradox():
    from medeval.agreement import cohens_kappa, gwet_ac1

    # 96 of 100 agree, but almost every item carries the same label.
    a = ["yes"] * 94 + ["no"] * 2 + ["yes"] * 2 + ["no"] * 2
    b = ["yes"] * 94 + ["yes"] * 2 + ["no"] * 2 + ["no"] * 2
    assert gwet_ac1(a, b) > 0.9 > cohens_kappa(a, b)


def test_gwet_ac1_hand_computed():
    from medeval.agreement import gwet_ac1

    # a = A A B B, b = A B B B: pa = .75; pi_A = 3/8, pi_B = 5/8; pe = 2*(3/8*5/8)/(2-1)... = .46875
    a, b = list("AABB"), list("ABBB")
    pe = (3 / 8) * (5 / 8) + (5 / 8) * (3 / 8)
    assert gwet_ac1(a, b) == pytest.approx((0.75 - pe) / (1 - pe))
