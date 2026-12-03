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

## How the code is verified

Wilson intervals and McNemar p-values are compared with `scipy`, and kappa with
`scikit-learn`, in the test suite. Property-based tests (Hypothesis) check symmetry, bounds and
monotonicity on generated inputs.

## Multiple comparisons: Holm's method

Testing every pair of k models at 0.05 inflates the chance of at least one false positive.
Holm's step-down method sorts the p-values, multiplies the smallest by k(k-1)/2, the next by one
less, and so on, keeping the result monotone and capped at 1. It controls the family-wise error
rate and is never less powerful than Bonferroni. `medeval compare-all` applies it.

## Effect size and the paired interval

`medeval compare` reports the accuracy difference with a paired bootstrap interval (questions
are resampled in pairs, so both models always see the same questions) and Cohen's h, the
standard effect size for two proportions (0.2 small, 0.5 medium, 0.8 large by convention).
A p-value alone cannot say whether a difference matters; the interval and h can.

## Power and sample size

The McNemar test only uses questions where the models disagree. Its power therefore depends on
how often they disagree, not just on the number of questions. medeval provides:

- `mcnemar_power(n, p_a_only, p_b_only)`: exact power for a planned set.
- `mcnemar_sample_size(difference, disagreement)`: questions needed (Connor 1987 normal
  approximation; confirm with the exact power).
- `minimum_detectable_difference(n, disagreement)`: the smallest gap a set of n questions can
  detect at 80% power. `medeval compare` prints it for your data.

Example: to detect a 5-point difference when the two models disagree on 20% of questions you need
about 630 questions, far more than a 24-question demo set.

## Gwet's AC1

Cohen's kappa collapses when almost every item has the same label, even if the raters agree on
nearly all of them (the kappa paradox). Gwet's AC1 stays stable in that situation, so
`medeval agreement` prints both.

## Contamination check

For each question the scanner normalises case, punctuation and Arabic spelling variants, then
looks for (1) the whole question stem and (2) the share of its n-grams (13 words by default)
that occur in your corpus. A question is flagged when the stem matches exactly or the overlap
reaches the threshold (0.5 by default). Common exam phrases can match by chance, so lower n
and threshold only with that in mind.
