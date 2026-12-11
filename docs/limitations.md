# When not to trust a medeval result

medeval reports honest uncertainty, but it cannot repair a weak benchmark.

- **Small question sets.** With 24 questions an accuracy interval spans 20 points or more, and
  the McNemar test can only separate models that differ a lot. `medeval compare` prints the
  smallest difference your set could detect at 80% power. If it is larger than the gap you
  care about, treat a non-significant result as "inconclusive", not "no difference".
- **Multiple comparisons.** Comparing many models multiplies false positives. Use
  `medeval compare-all`, which reports Holm-adjusted p-values, and read those.
- **Contamination.** A model may have seen the questions during training. `medeval
  contamination` finds overlap with text you provide. A clean result means "not found in this
  corpus", never "the model has not seen it".
- **Answer extraction.** Scores depend on finding the chosen letter in free text. Check the
  `unanswered` count; many unanswered items usually mean the prompt or extractor needs work.
- **Recall is not practice.** Multiple-choice accuracy does not show safe clinical reasoning
  or handling of missing information.
- **Not a medical device.** medeval is for research and evaluation only. It gives no medical
  advice and must not be used to make clinical decisions.
