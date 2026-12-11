# Statistics guide

- **95% interval (Wilson):** the range of true accuracies compatible with the data. 18 of 20
  correct gives roughly 70% to 97%. Wide intervals mean a small set, not a bad model.
- **Exact McNemar p-value:** uses only the questions where two models disagree. A small p means
  the disagreements are not a fair coin flip.
- **Holm-adjusted p-value:** the p-value after correcting for comparing many pairs. Use it when
  there are three or more models.
- **Paired difference interval:** the accuracy gap (A minus B) with its uncertainty. If it
  includes 0, there is no reliable difference on this set.
- **Cohen's h:** effect size for two proportions. About 0.2 small, 0.5 medium, 0.8 large by
  convention.
- **Power note:** the smallest gap the set can detect 80% of the time. If it is bigger than the
  gap you care about, the result is inconclusive.
- **Kappa and Gwet's AC1:** agreement beyond chance. When one label dominates, kappa can look
  low even though raters agree; AC1 is steadier.
- **Contamination:** share of questions whose text appears in a corpus. Only as good as the
  corpus you supply.
