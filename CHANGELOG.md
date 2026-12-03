# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-03

### Added
- `medeval compare-all`: every pairwise comparison of three or more runs with Holm-adjusted
  p-values.
- `medeval compare` now reports the accuracy difference with a paired bootstrap interval,
  Cohen's h, and the smallest difference the question set can detect at 80% power.
- `medeval.stats`: Holm adjustment, Cohen's h, paired difference interval, exact McNemar power,
  sample-size planning and minimum detectable difference. No new runtime dependencies.
- Gwet's AC1 next to Cohen's kappa in `medeval agreement` (stable under the kappa paradox).
- `medeval contamination`: finds questions whose stem or n-grams appear in a text corpus you
  provide (.txt, .md, .jsonl, or folders), with Arabic spelling normalisation.
- `medeval doctor`: environment check that reports whether an API key exists without ever
  printing it.
- `--json` on validate, run, report, compare, compare-all, agreement, rubric, contamination
  and doctor, so scripts and AI agents can read results without parsing text.
- Answer extraction understands Arabic statements such as "الإجابة: ب".
- Documentation pages: Validity (what each statistic is checked against) and Limitations.
- `py.typed` marker so type checkers use the package's annotations.
- `skill/` folder with a SKILL.md and `scripts/build_skill.py`, which builds a lightweight zip
  with an option to leave out the Anthropic provider.
- Tests checking Holm against statsmodels and power against brute-force enumeration.

### Changed
- `Comparison` and `Agreement` gained fields with defaults, so existing code keeps working.

## [Unreleased]

### Added
- pre-commit hooks, Dependabot, CodeQL scanning and a tag-driven release workflow.
- MkDocs documentation site published with GitHub Pages.
- Dockerfile, package build check and image smoke test in CI.
- Issue and pull request templates, security policy, code of conduct and CITATION.cff.

## [0.2.0] - 2026-11-14

### Added
- Retries with exponential backoff, concurrent workers and resumable checkpoints for long runs.
- Bootstrap confidence intervals (`medeval report --ci bootstrap`).
- Cohen's kappa with linear and quadratic weights, and a `medeval agreement` command.
- Property-based tests (Hypothesis) and cross-checks against scipy and scikit-learn.

### Fixed
- Datasets, replay files and checkpoints are split on newline only, so U+2028 and similar
  characters inside a JSON string can no longer break a line.

## [0.1.0] - 2026-11-14

### Added
- JSONL dataset loader with validation.
- Answer-letter extraction from free-form model output.
- Model clients: random baseline, simulated, replay and Anthropic.
- Accuracy with Wilson confidence intervals, broken down by specialty and difficulty.
- Paired comparison of two runs with an exact McNemar test.
- Weighted-checklist rubric scorer for free-text answers.
- Markdown reports and a `medeval` command-line interface.
- Test suite, strict typing, linting and GitHub Actions CI.
