"""Markdown reports."""

from __future__ import annotations

from medeval.compare import Comparison, PairResult
from medeval.metrics import IntervalMethod, Summary, breakdown, summarize
from medeval.runner import Run


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _row(label: str, s: Summary) -> str:
    interval = f"{_pct(s.ci_low)} to {_pct(s.ci_high)}"
    return f"| {label} | {s.n} | {s.correct} | {_pct(s.accuracy)} | {interval} |"


def _table(title: str, groups: dict[str, Summary], method: str) -> list[str]:
    lines = [
        f"## {title}",
        "",
        f"| Group | N | Correct | Accuracy | 95% CI ({method}) |",
        "|---|---|---|---|---|",
    ]
    lines += [_row(name, s) for name, s in groups.items()]
    return [*lines, ""]


def render_markdown(run: Run, interval: IntervalMethod = "wilson") -> str:
    overall = summarize(run.results, interval)
    errors = [r for r in run.results if r.error]
    misses = [r for r in run.results if not r.correct]

    lines = [
        f"# Evaluation report: {run.model}",
        "",
        f"- Dataset: `{run.dataset}`",
        f"- Created: {run.created_at}",
        f"- Questions: {overall.n}, unanswered: {overall.unanswered}, call errors: {len(errors)}",
        "",
        *_table("Overall", {"all": overall}, interval),
        *_table("By specialty", breakdown(run.results, "specialty", interval), interval),
        *_table("By difficulty", breakdown(run.results, "difficulty", interval), interval),
    ]
    if misses:
        lines += ["## Missed questions", ""]
        for r in misses:
            lines.append(f"- `{r.question_id}`: gold {r.gold}, predicted {r.predicted or 'none'}")
        lines.append("")
    return "\n".join(lines)


def render_comparison(a: Run, b: Run, result: Comparison) -> str:
    verdict = "significant at 0.05" if result.p_value < 0.05 else "not significant at 0.05"
    return "\n".join(
        [
            f"# Comparison: {a.model} vs {b.model}",
            "",
            f"- Shared questions: {result.shared}",
            f"- Accuracy A ({a.model}): {_pct(result.accuracy_a)}",
            f"- Accuracy B ({b.model}): {_pct(result.accuracy_b)}",
            f"- Both correct: {result.both_correct}, both wrong: {result.both_wrong}",
            f"- Only A correct: {result.a_only}, only B correct: {result.b_only}",
            f"- Exact McNemar p-value: {result.p_value:.4f} ({verdict})",
            f"- Accuracy difference (A minus B): {result.difference * 100:+.1f} points, "
            f"95% paired bootstrap CI {result.diff_low * 100:+.1f} "
            f"to {result.diff_high * 100:+.1f}",
            f"- Effect size (Cohen's h): {result.effect_size_h:+.2f}",
            f"- {_power_note(result)}",
            "",
        ]
    )


def _power_note(result: Comparison) -> str:
    mdd = result.min_detectable_difference
    if result.a_only + result.b_only == 0:
        return "The models never disagree on this set, so it cannot separate them."
    if mdd is None:
        return (
            f"With {result.shared} questions and this disagreement rate, the set cannot reliably "
            "detect a difference between these models (80% power)."
        )
    note = f"With {result.shared} questions the smallest difference detectable at 80% power is "
    note += f"about {mdd * 100:.1f} points."
    if result.shared < 30:
        note += " The set is small, so treat a non-significant result as inconclusive."
    return note


def render_family(pairs: list[PairResult]) -> str:
    """Table of all pairwise comparisons with Holm-adjusted p-values."""
    lines = [
        "# Pairwise comparisons (Holm-adjusted)",
        "",
        "| A | B | Shared | Diff (A-B) | 95% CI | p | p (Holm) | Verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pair in pairs:
        c = pair.comparison
        verdict = "significant" if pair.p_adjusted < 0.05 else "not significant"
        lines.append(
            f"| {pair.a} | {pair.b} | {c.shared} | {c.difference * 100:+.1f} | "
            f"{c.diff_low * 100:+.1f} to {c.diff_high * 100:+.1f} | {c.p_value:.4f} | "
            f"{pair.p_adjusted:.4f} | {verdict} |"
        )
    lines += ["", "Verdicts use the Holm-adjusted p-value against 0.05.", ""]
    return "\n".join(lines)
