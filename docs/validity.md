# Validity: how the numbers are checked

A statistics tool is only useful if its numbers are right. Every statistic in medeval is
compared in the test suite with an independent implementation, so you can see what is verified
and how closely.

| Statistic | Checked against | Tolerance |
|---|---|---|
| Wilson interval | `scipy.stats.binomtest(...).proportion_ci(method="wilson")` | 0.002 |
| Exact McNemar p-value | `scipy.stats.binomtest` on the discordant pairs | 1e-12 |
| Cohen's kappa (none, linear, quadratic) | `sklearn.metrics.cohen_kappa_score` | 1e-9 |
| Holm adjustment | `statsmodels.stats.multitest.multipletests(method="holm")` | 1e-12 |
| McNemar power | brute-force enumeration with `scipy.stats.binom` and `binomtest` | 1e-9 |
| Sample size | Connor (1987) formula evaluated with `scipy.stats.norm` | exact |
| Gwet's AC1 | hand-computed example and the kappa-paradox case | exact |

The suite also runs property-based tests (Hypothesis) for symmetry, bounds and monotonicity.
Run them yourself with `pip install -e ".[dev]"` then `pytest tests/test_reference_implementations.py tests/test_stats.py`.

What this does **not** prove: that your benchmark measures clinical ability. See
[Limitations](limitations.md).
