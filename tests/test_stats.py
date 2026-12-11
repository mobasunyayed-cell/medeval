import math
import random

import pytest

from medeval.stats import (
    cohens_h,
    holm_adjust,
    mcnemar_power,
    mcnemar_sample_size,
    minimum_detectable_difference,
    paired_difference_interval,
)

# ---- Holm ----


def test_holm_known_values():
    # Hand-computed: sorted p = .01, .02, .04 -> *3, *2, *1 -> .03, .04, .04 (monotone)
    assert holm_adjust([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_holm_caps_at_one_and_keeps_order():
    assert holm_adjust([0.6, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm_adjust([]) == []


def test_holm_rejects_invalid_p_values():
    with pytest.raises(ValueError):
        holm_adjust([0.2, 1.5])


def test_holm_matches_statsmodels():
    multipletests = pytest.importorskip("statsmodels.stats.multitest").multipletests
    rng = random.Random(7)
    for _ in range(50):
        ps = [rng.random() ** 2 for _ in range(rng.randint(1, 12))]
        expected = multipletests(ps, method="holm")[1]
        assert holm_adjust(ps) == pytest.approx(list(expected), abs=1e-12)


# ---- effect size ----


def test_cohens_h_zero_and_antisymmetric():
    assert cohens_h(0.5, 0.5) == 0.0
    assert cohens_h(0.9, 0.6) == pytest.approx(-cohens_h(0.6, 0.9))


def test_cohens_h_known_value():
    # h = 2*asin(sqrt(.9)) - 2*asin(sqrt(.5)) = 2.4981 - 1.5708
    assert cohens_h(0.9, 0.5) == pytest.approx(0.9273, abs=1e-4)


def test_cohens_h_rejects_out_of_range():
    with pytest.raises(ValueError):
        cohens_h(1.2, 0.5)


# ---- paired difference ----


def test_paired_difference_basics():
    a = [True, True, True, False] * 10
    b = [True, False, False, False] * 10
    diff, low, high = paired_difference_interval(a, b)
    assert diff == pytest.approx(0.5)
    assert low <= diff <= high
    assert paired_difference_interval(a, b) == (diff, low, high)  # deterministic


def test_paired_difference_identical_models_is_zero():
    outcomes = [True, False, True, True]
    assert paired_difference_interval(outcomes, outcomes) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("args", [([True], [True, False]), ([], [])])
def test_paired_difference_rejects_bad_input(args):
    with pytest.raises(ValueError):
        paired_difference_interval(*args)


# ---- power and sample size ----


def test_power_is_below_alpha_without_a_real_difference():
    # Exact tests are conservative, so power at no difference never exceeds alpha.
    assert mcnemar_power(200, 0.1, 0.1) <= 0.05


def test_power_grows_with_n_and_with_difference():
    assert mcnemar_power(50, 0.15, 0.05) < mcnemar_power(200, 0.15, 0.05)
    assert mcnemar_power(200, 0.12, 0.08) < mcnemar_power(200, 0.18, 0.02)


def test_power_matches_brute_force_enumeration():
    stats = pytest.importorskip("scipy.stats")
    n, pa, pb, alpha = 40, 0.2, 0.05, 0.05
    expected = 0.0
    disagree = pa + pb
    for d in range(1, n + 1):
        weight = stats.binom.pmf(d, n, disagree)
        for x in range(d + 1):
            if stats.binomtest(x, d, 0.5).pvalue <= alpha:
                expected += weight * stats.binom.pmf(x, d, pa / disagree)
    assert mcnemar_power(n, pa, pb, alpha) == pytest.approx(expected, abs=1e-9)


def test_sample_size_matches_normal_formula_from_scipy():
    stats = pytest.importorskip("scipy.stats")
    delta, psi, power, alpha = 0.05, 0.2, 0.8, 0.05
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    expected = math.ceil((za * math.sqrt(psi) + zb * math.sqrt(psi - delta**2)) ** 2 / delta**2)
    assert mcnemar_sample_size(delta, psi, power, alpha) == expected


def test_sample_size_gives_roughly_the_requested_power():
    n = mcnemar_sample_size(0.08, 0.2)
    achieved = mcnemar_power(n, (0.2 + 0.08) / 2, (0.2 - 0.08) / 2)
    assert 0.74 <= achieved <= 0.9


@pytest.mark.parametrize("delta, psi", [(0.0, 0.2), (0.3, 0.2), (0.1, 1.5)])
def test_sample_size_rejects_impossible_inputs(delta, psi):
    with pytest.raises(ValueError):
        mcnemar_sample_size(delta, psi)


def test_minimum_detectable_difference_inverts_sample_size():
    mdd = minimum_detectable_difference(500, 0.2)
    assert mdd is not None
    assert mcnemar_sample_size(mdd, 0.2) <= 500 < mcnemar_sample_size(mdd * 0.97, 0.2)


def test_minimum_detectable_difference_is_none_for_tiny_sets():
    assert minimum_detectable_difference(24, 0.2) is None
    assert minimum_detectable_difference(24, 0.5) is not None


def test_power_rejects_bad_rates():
    with pytest.raises(ValueError):
        mcnemar_power(10, 0.8, 0.5)
