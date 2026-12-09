import random

import pytest

from medeval.compare import mcnemar_exact
from medeval.power import mcnemar_power, minimum_detectable_difference, required_pairs


def test_equal_rates_give_only_the_false_positive_rate():
    # an exact test is conservative, so the rejection rate sits at or below alpha
    assert mcnemar_power(200, 0.05, 0.05) <= 0.05


def test_no_disagreement_means_no_power():
    assert mcnemar_power(100, 0.0, 0.0) == 0.0


def test_power_grows_with_the_size_of_the_effect():
    weak = mcnemar_power(300, 0.05, 0.04)
    medium = mcnemar_power(300, 0.06, 0.03)
    strong = mcnemar_power(300, 0.09, 0.01)
    assert weak < medium < strong <= 1.0


def test_power_is_symmetric_in_the_two_conditions():
    assert mcnemar_power(120, 0.08, 0.02) == pytest.approx(mcnemar_power(120, 0.02, 0.08))


@pytest.mark.parametrize(
    "n, a, b", [(50, 0.1, 0.02), (100, 0.06, 0.02), (300, 0.08, 0.03), (37, 0.2, 0.1)]
)
def test_matches_a_direct_enumeration(n, a, b):
    stats = pytest.importorskip("scipy.stats")
    pd = a + b
    q = a / pd
    total = 0.0
    for d in range(n + 1):
        weight = stats.binom.pmf(d, n, pd)
        reject = sum(
            stats.binom.pmf(k, d, q)
            for k in range(d + 1)
            if mcnemar_exact(min(k, d - k), max(k, d - k)) <= 0.05
        )
        total += weight * reject
    assert mcnemar_power(n, a, b) == pytest.approx(total, abs=1e-9)


def test_matches_a_monte_carlo_simulation():
    n, a, b = 150, 0.07, 0.02
    rng = random.Random(5)
    rejected = 0
    trials = 6000
    for _ in range(trials):
        a_only = b_only = 0
        for _ in range(n):
            u = rng.random()
            if u < a:
                a_only += 1
            elif u < a + b:
                b_only += 1
        rejected += mcnemar_exact(a_only, b_only) <= 0.05
    assert mcnemar_power(n, a, b) == pytest.approx(rejected / trials, abs=0.03)


def test_required_pairs_reaches_the_target_and_is_minimal_enough():
    n = required_pairs(0.07, 0.02, power=0.8)
    assert mcnemar_power(n, 0.07, 0.02) >= 0.8
    assert mcnemar_power(n - 5, 0.07, 0.02) < 0.8


def test_required_pairs_rejects_an_impossible_design():
    with pytest.raises(ValueError, match="equal"):
        required_pairs(0.05, 0.05)
    with pytest.raises(ValueError, match="more than"):
        required_pairs(0.0011, 0.001, max_n=500)


def test_minimum_detectable_difference_round_trips():
    gap = minimum_detectable_difference(300, 0.10, power=0.8)
    share = (gap / 0.10 + 1) / 2  # share of disagreements that favour A
    assert mcnemar_power(300, 0.10 * share, 0.10 * (1 - share)) == pytest.approx(0.8, abs=0.03)
    assert 0 < gap < 0.10


def test_minimum_detectable_difference_shrinks_with_more_questions():
    assert minimum_detectable_difference(1000, 0.1) < minimum_detectable_difference(200, 0.1)


def test_minimum_detectable_difference_flags_a_hopeless_design():
    with pytest.raises(ValueError, match="cannot reach"):
        minimum_detectable_difference(5, 0.1)


@pytest.mark.parametrize(
    "call",
    [
        lambda: mcnemar_power(0, 0.1, 0.1),
        lambda: mcnemar_power(10, 0.7, 0.5),
        lambda: mcnemar_power(10, -0.1, 0.1),
        lambda: mcnemar_power(10, 0.1, 0.1, alpha=1.5),
        lambda: required_pairs(0.1, 0.05, power=1.2),
        lambda: minimum_detectable_difference(100, 0.0),
    ],
)
def test_invalid_arguments(call):
    with pytest.raises(ValueError):
        call()
