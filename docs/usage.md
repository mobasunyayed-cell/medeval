# Usage

## Dataset format

One JSON object per line. Lines starting with `#` are comments.

```json
{"id": "anat-001", "question": "Which nerve ...?", "options": {"A": "Ulnar", "B": "Median", "C": "Radial", "D": "Axillary"}, "answer": "C", "specialty": "anatomy", "difficulty": "easy"}
```

## Commands

| Command | Purpose |
|---|---|
| `medeval validate DATA` | Check a dataset file |
| `medeval run --data DATA --model SPEC --out RUN` | Evaluate a model |
| `medeval report RUN [--ci wilson\|bootstrap] [--out FILE]` | Markdown report |
| `medeval compare RUN_A RUN_B` | Paired comparison: exact McNemar, paired CI, effect size, power note |
| `medeval compare-all RUN_A RUN_B RUN_C ...` | All pairs of 3+ runs with Holm-adjusted p-values |
| `medeval agreement RUN_A RUN_B` | Cohen's kappa and Gwet's AC1 between two runs |
| `medeval contamination --data DATA --corpus PATH...` | Flag questions found in a text corpus |
| `medeval doctor [--data DATA]` | Check the environment (never prints secrets) |
| `medeval rubric --rubric R --response FILE` | Score free text against a checklist |

## Models

| Spec | Meaning |
|---|---|
| `random[:seed]` | Chance baseline |
| `simulated:<p>` | Knows the answer, right with probability `p` (demos and tests) |
| `replay:<file.jsonl>` | Answers you collected elsewhere |
| `anthropic:<model-id>` | Anthropic API (needs the `anthropic` extra and `ANTHROPIC_API_KEY`) |

## Long runs

```bash
medeval run --data data/sample_mcq.jsonl --model anthropic:claude-sonnet-5-5 \
  --out runs/claude.json --workers 4 --retries 3 --checkpoint runs/claude.ckpt.jsonl
```

Rerun the same command after an interruption and only missing or failed questions are asked.

## Docker

```bash
docker build -t medeval .
docker run --rm medeval validate data/sample_mcq.jsonl
```

## Machine-readable output

Add `--json` to validate, run, report, compare, compare-all, agreement, rubric,
contamination or doctor. NaN values become `null`, so the output is always valid JSON.

```bash
medeval compare-all runs/a.json runs/b.json runs/c.json --json
medeval doctor --json
```

## Checking for contamination

```bash
medeval contamination --data data/sample_mcq.jsonl --corpus public_questions/ --json
```

The corpus can be files or folders of `.txt`, `.md` and `.jsonl`. The default flags a question
when its stem appears verbatim or half of its 13-word n-grams appear in the corpus.
