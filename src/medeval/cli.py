"""Command-line interface.

Commands: ``validate | run | report | compare | agreement | flips | rubric`` and the planning
helpers ``power | sample-size | mdd | adjust``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from medeval import __version__
from medeval.agreement import run_agreement
from medeval.compare import CompareError, paired_compare
from medeval.dataset import DatasetError, load_questions
from medeval.metrics import summarize
from medeval.models import ModelError, make_model
from medeval.multiplicity import benjamini_hochberg, holm
from medeval.power import mcnemar_power, minimum_detectable_difference, required_pairs
from medeval.report import render_comparison, render_flips, render_markdown
from medeval.robustness import analyze_flips
from medeval.rubric import RubricError, load_rubric, score_response
from medeval.runner import RunFormatError, load_run, make_run, run_eval, save_run


class UsageError(ValueError):
    """Raised when the arguments of a planning command make no sense."""


_USER_ERRORS = (DatasetError, ModelError, RunFormatError, CompareError, RubricError, UsageError)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medeval", description="Evaluate language-model answers on medical questions."
    )
    parser.add_argument("--version", action="version", version=f"medeval {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="check a dataset file")
    p.add_argument("data")

    p = sub.add_parser("run", help="evaluate a model on a dataset")
    p.add_argument("--data", required=True)
    p.add_argument(
        "--model", required=True, help="random | simulated:0.8 | replay:FILE | anthropic:ID"
    )
    p.add_argument("--out", required=True, help="where to save the run (JSON)")
    p.add_argument("--limit", type=int, help="only use the first N questions")
    p.add_argument("--workers", type=int, default=1, help="questions to ask at the same time")
    p.add_argument("--retries", type=int, default=0, help="extra attempts after a failed call")
    p.add_argument("--backoff", type=float, default=1.0, help="first retry delay in seconds")
    p.add_argument("--checkpoint", help="append answers here and resume from it if it exists")

    p = sub.add_parser("report", help="print a Markdown report for a saved run")
    p.add_argument("run")
    p.add_argument("--out", help="write the report to a file instead of printing it")
    p.add_argument(
        "--ci", choices=["wilson", "bootstrap"], default="wilson", help="interval method"
    )

    p = sub.add_parser("compare", help="paired comparison of two saved runs")
    p.add_argument("run_a")
    p.add_argument("run_b")

    p = sub.add_parser("agreement", help="Cohen's kappa between the answers of two runs")
    p.add_argument("run_a")
    p.add_argument("run_b")

    p = sub.add_parser(
        "flips", help="how many answers change between a baseline run and a perturbed run"
    )
    p.add_argument("baseline")
    p.add_argument("variant")

    p = sub.add_parser("rubric", help="score a free-text response against a rubric")
    p.add_argument("--rubric", required=True)
    p.add_argument("--response", required=True, help="text file containing the response")

    p = sub.add_parser("power", help="exact power of a paired comparison with N questions")
    _add_design_arguments(p)
    p.add_argument("--n", type=int, required=True, help="number of paired questions")

    p = sub.add_parser("sample-size", help="paired questions needed to reach a target power")
    _add_design_arguments(p)
    p.add_argument("--target-power", type=float, default=0.8)

    p = sub.add_parser("mdd", help="smallest accuracy difference N questions can detect")
    p.add_argument("--n", type=int, required=True, help="number of paired questions")
    p.add_argument(
        "--discordance", type=float, required=True, help="expected share of questions that differ"
    )
    p.add_argument("--target-power", type=float, default=0.8)
    p.add_argument("--alpha", type=float, default=0.05)

    p = sub.add_parser("adjust", help="correct a list of p-values for multiple comparisons")
    p.add_argument("pvalues", nargs="+", type=float)
    p.add_argument("--method", choices=["bh", "holm"], default="bh")
    return parser


def _add_design_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--a-only", type=float, required=True, help="share only A gets right")
    p.add_argument("--b-only", type=float, required=True, help="share only B gets right")
    p.add_argument("--alpha", type=float, default=0.05)


def _cmd_validate(args: argparse.Namespace) -> int:
    questions = load_questions(args.data)
    specialties = sorted({q.specialty for q in questions})
    print(f"OK: {len(questions)} questions, specialties: {', '.join(specialties)}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    questions = load_questions(args.data)
    if args.limit is not None:
        if args.limit < 1:
            raise DatasetError("--limit must be at least 1")
        questions = questions[: args.limit]
    model = make_model(args.model)
    if args.checkpoint and Path(args.checkpoint).exists():
        print(f"resuming from checkpoint {args.checkpoint}", file=sys.stderr)
    try:
        results = run_eval(
            model,
            questions,
            workers=args.workers,
            retries=args.retries,
            backoff=args.backoff,
            checkpoint=args.checkpoint,
        )
    except ValueError as exc:
        raise DatasetError(str(exc)) from exc
    run = make_run(model.name, Path(args.data).name, results)
    save_run(args.out, run)
    s = summarize(run.results)
    print(
        f"{model.name}: {s.correct}/{s.n} correct ({s.accuracy:.1%}, "
        f"95% CI {s.ci_low:.1%} to {s.ci_high:.1%}), {s.unanswered} unanswered. Saved to {args.out}"
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    text = render_markdown(load_run(args.run), args.ci)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Report written to {args.out}")
    else:
        print(text)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    a, b = load_run(args.run_a), load_run(args.run_b)
    print(render_comparison(a, b, paired_compare(a, b)))
    return 0


def _cmd_agreement(args: argparse.Namespace) -> int:
    result = run_agreement(load_run(args.run_a), load_run(args.run_b))
    print(f"shared questions: {result.shared}")
    print(f"percent agreement: {result.percent_agreement:.1%}")
    print(f"Cohen's kappa: {result.kappa:.3f} ({result.interpretation})")
    return 0


def _cmd_flips(args: argparse.Namespace) -> int:
    baseline, variant = load_run(args.baseline), load_run(args.variant)
    print(render_flips(baseline, variant, analyze_flips(baseline, variant)))
    return 0


def _cmd_power(args: argparse.Namespace) -> int:
    try:
        value = mcnemar_power(args.n, args.a_only, args.b_only, args.alpha)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    print(f"power: {value:.1%} ({args.n} pairs, alpha {args.alpha:g})")
    return 0


def _cmd_sample_size(args: argparse.Namespace) -> int:
    try:
        n = required_pairs(args.a_only, args.b_only, args.target_power, args.alpha)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    print(f"{n} paired questions for {args.target_power:.0%} power (alpha {args.alpha:g})")
    return 0


def _cmd_mdd(args: argparse.Namespace) -> int:
    try:
        gap = minimum_detectable_difference(args.n, args.discordance, args.target_power, args.alpha)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    print(
        f"smallest detectable accuracy difference: {gap:.1%} "
        f"({args.n} pairs, {args.discordance:.0%} expected disagreement, "
        f"{args.target_power:.0%} power)"
    )
    return 0


def _cmd_adjust(args: argparse.Namespace) -> int:
    try:
        adjusted = benjamini_hochberg(args.pvalues) if args.method == "bh" else holm(args.pvalues)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    label = "BH q-value" if args.method == "bh" else "Holm p-value"
    print(f"| raw p | {label} |")
    print("|---|---|")
    for raw, adj in zip(args.pvalues, adjusted, strict=True):
        print(f"| {raw:.4g} | {adj:.4g} |")
    return 0


def _cmd_rubric(args: argparse.Namespace) -> int:
    rubric = load_rubric(args.rubric)
    response = Path(args.response)
    if not response.is_file():
        raise RubricError(f"response file not found: {response}")
    result = score_response(response.read_text(encoding="utf-8"), rubric)
    print(f"score: {result.score:.2f} ({result.earned:g}/{result.possible:g})")
    print(f"matched: {', '.join(result.matched) or '-'}")
    print(f"missed: {', '.join(result.missed) or '-'}")
    print(f"violations: {', '.join(result.violations) or '-'}")
    return 0


_COMMANDS = {
    "validate": _cmd_validate,
    "run": _cmd_run,
    "report": _cmd_report,
    "compare": _cmd_compare,
    "agreement": _cmd_agreement,
    "flips": _cmd_flips,
    "rubric": _cmd_rubric,
    "power": _cmd_power,
    "sample-size": _cmd_sample_size,
    "mdd": _cmd_mdd,
    "adjust": _cmd_adjust,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except _USER_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
