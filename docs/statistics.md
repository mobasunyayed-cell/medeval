# Statistics

## Wilson interval (default)

For `k` correct out of `n`, the Wilson score interval stays inside 0 to 1 and behaves well for
small `n`, unlike the textbook normal approximation. With 22 of 24 correct it gives 74.2% to
97.7%.

## Bootstrap interval

Resamples the question outcomes with replacement and takes the 2.5th and 97.5th percentiles.
It assumes nothing about the distribution, but collapses when every outcome is the same, so
Wilson remains the default.

## Exact McNemar test

Only questions where two models disagree carry information. Let `b` be the questions only A got
right and `c` the ones only B got right. Under the null hypothesis each disagreement is a fair
coin flip, so the two-sided p-value is `2 * P(X <= min(b, c))` for `X ~ Binomial(b + c, 0.5)`,
capped at 1.

## Cohen's kappa

Agreement beyond chance: `kappa = 1 - observed disagreement / expected disagreement`. 1 is
perfect agreement, 0 is chance level, negative is worse than chance. Linear and quadratic
weights treat the categories as ordered, so near misses cost less than far misses. The verbal
labels (slight, fair, moderate, substantial, almost perfect) follow Landis and Koch (1977) and
are conventions, not laws.

## Paired difference interval

For a baseline and a perturbed run on the same questions, let `b` be the questions right only
in the baseline (harmful flips) and `c` those right only in the variant (helpful flips). The
accuracy difference is `(c - b) / n`. The interval adds one half to each of the four cells
(Agresti and Min, 2005) and then uses the Wald formula with `n + 2` pairs. Without the
adjustment the interval is too narrow when disagreements are few and has zero width when there
are none. The tests simulate its coverage for several disagreement patterns.

## Power of the exact McNemar test

With `n` paired questions, the number of disagreements `D` is `Binomial(n, p_a + p_b)`. Given
`D = d`, the number won by A is `Binomial(d, p_a / (p_a + p_b))`. For each `d` the exact test
rejects when the smaller count is at most a critical value, found from the null
`Binomial(d, 0.5)`. Power is the sum over `d` of `P(D = d)` times the chance of landing in that
rejection region. The sample size is the smallest `n` that reaches the target, with the next ten
sizes checked because the power of an exact test is not perfectly smooth in `n`. The minimum
detectable difference fixes the expected disagreement rate and searches for the smallest net gap
that reaches the target power.

## Multiple comparisons

Benjamini-Hochberg controls the expected share of false discoveries and is the usual choice for
many model or condition comparisons. Holm controls the chance of any false positive and is valid
under any dependence, so it is the stricter choice. Both return adjusted p-values in the input
order.

## How the code is verified

Wilson intervals and McNemar p-values are compared with `scipy`, kappa with `scikit-learn`, and
the multiplicity corrections with `statsmodels`, in the test suite. Power is compared with a
direct enumeration and a Monte Carlo simulation. Property-based tests (Hypothesis) check symmetry, bounds and
monotonicity on generated inputs.
