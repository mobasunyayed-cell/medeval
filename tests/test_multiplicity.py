import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from medeval.multiplicity import benjamini_hochberg, holm

pvalue_lists = st.lists(st.floats(min_value=0.0, max_value=1.0), min_size=1, max_size=40)


def test_known_values():
    # the textbook example: m = 5, sorted p-values 0.01, 0.02, 0.03, 0.04, 0.05
    assert benjamini_hochberg([0.01, 0.02, 0.03, 0.04, 0.05]) == pytest.approx([0.05] * 5)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_empty_input_is_allowed():
    assert benjamini_hochberg([]) == []
    assert holm([]) == []


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_out_of_range_p_values_are_rejected(bad):
    with pytest.raises(ValueError, match="between 0 and 1"):
        benjamini_hochberg([0.2, bad])
    with pytest.raises(ValueError, match="between 0 and 1"):
        holm([bad])


def test_input_order_is_kept():
    p = [0.5, 0.001, 0.2]
    adjusted = benjamini_hochberg(p)
    assert adjusted[1] == min(adjusted)
    assert adjusted[0] == max(adjusted)


@given(pvalue_lists)
def test_adjusted_values_are_valid_and_never_smaller(p):
    for method in (benjamini_hochberg, holm):
        adjusted = method(p)
        assert len(adjusted) == len(p)
        assert all(0.0 <= a <= 1.0 for a in adjusted)
        assert all(a >= raw - 1e-12 for a, raw in zip(adjusted, p, strict=True))


@given(pvalue_lists)
def test_adjustment_keeps_the_order_of_the_evidence(p):
    for method in (benjamini_hochberg, holm):
        adjusted = method(p)
        for i in range(len(p)):
            for j in range(len(p)):
                if p[i] < p[j]:
                    assert adjusted[i] <= adjusted[j] + 1e-12


@given(pvalue_lists)
def test_holm_is_at_least_as_strict_as_benjamini_hochberg(p):
    for h, b in zip(holm(p), benjamini_hochberg(p), strict=True):
        assert h >= b - 1e-12


def test_matches_statsmodels():
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    rng = random.Random(11)
    for _ in range(200):
        p = [rng.random() ** rng.choice([1, 3]) for _ in range(rng.randint(1, 30))]
        for ours, name in ((benjamini_hochberg, "fdr_bh"), (holm, "holm")):
            reference = multitest.multipletests(p, method=name)[1]
            assert ours(p) == pytest.approx(list(reference), abs=1e-12)
