---
name: medeval
description: Use when someone wants to evaluate or compare language models on medical questions with honest statistics. Covers confidence intervals, paired significance tests, multiple-comparison correction, power checks, rater agreement and a contamination check. Research and evaluation only, not medical advice.
---

# medeval: evaluate LLM answers on medical questions

Use this skill when a person asks questions such as: "Is model A more accurate than model B on
these medical questions?", "How many questions do I need?", "Do my two raters agree?",
"Could my benchmark be in the training data?".

Research and evaluation only. Never use it to give medical advice or make clinical decisions.

## Decision tree

1. **No dataset yet?** Ask for a JSONL file (see `references/dataset-format.md`). Run
   `medeval validate DATA` first and fix every error before anything else.
2. **Check the environment** once: `medeval doctor --data DATA --json`. Fix any FAIL line.
3. **Have model answers already?** Use `replay:FILE.jsonl`. Otherwise `anthropic:ID` needs the
   user's own `ANTHROPIC_API_KEY`; never ask them to paste a key into the chat.
4. **One model:** `medeval run ... --json`, then `medeval report RUN --json`.
5. **Two models:** `medeval compare RUN_A RUN_B --json`.
6. **Three or more:** `medeval compare-all RUN... --json` and read `p_adjusted`, not `p_value`.
7. **Two raters or models labelling the same items:** `medeval agreement A B --json`. Quote both
   kappa and Gwet's AC1 when one label dominates.
8. **Free-text answers:** `medeval rubric --rubric R --response FILE --json`.
9. **Worried the questions leaked:** `medeval contamination --data DATA --corpus PATH --json`.

## Output template

Always report, in this order: sample size, accuracy with its 95% interval, the test and its
(adjusted) p-value, the accuracy difference with its interval, effect size, and the power note.
Then one plain sentence: what the data can and cannot support.

## Guardrails

- With fewer than about 30 shared questions, say the result is **inconclusive** even if p < 0.05
  or p > 0.05; quote the minimum detectable difference the tool prints.
- Never claim "A is better than B" when the interval for the difference includes zero or the
  adjusted p-value is at least 0.05. Say "no reliable difference on this set".
- `simulated:` and `random:` models are stand-ins for demos and baselines. Never present their
  numbers as real model performance.
- Do not give medical advice, and do not use results to judge clinical safety.
- A clean contamination result means "not found in the supplied corpus", nothing more.
- Many unanswered items usually mean the prompt or answer format needs fixing, not that the
  model is bad.
- Do not evaluate datasets that contain patient-identifiable information.

## Errors and recovery

- Exit code 2 and an `error:` line: a user mistake (bad file, bad option). Read the message,
  fix the input, rerun.
- A long run that stops: rerun the same command with the same `--checkpoint` file and only the
  missing questions are asked again.
- `doctor` exits 1: fix the FAIL lines it printed and rerun it.

## More detail

- `references/statistics-guide.md`: what each number means and when to trust it.
- `references/dataset-format.md`: the JSONL format, including Arabic questions.
