"""Command-line interface for medeval.

Every command that prints results also accepts ``--json``, so scripts and AI agents can read
the output without parsing text.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any

from medeval import __version__
from medeval.agreement import run_agreement
from medeval.compare import CompareError, compare_all, paired_compare
from medeval.contamination import (
    DEFAULT_NGRAM,
    DEFAULT_THRESHOLD,
    ContaminationError,
    collect_corpus,
    scan,
)
from medeval.dataset import DatasetError, load_questions
from medeval.doctor import is_healthy, run_doctor
from medeval.metrics import breakdown, summarize
from medeval.models import ModelError, make_model
from medeval.report import render_comparison, render_family, render_markdown
from medeval.rubric import RubricError, load_rubric, score_response
from medeval.runner import RunFormatError, load_run, make_run, run_eval, save_run

_USER_ERRORS = (
    DatasetError,
    ModelError,
    RunFormatError,
    CompareError,
    RubricError,
    ContaminationError,
)


def _plain(value: Any) -> Any:
    """Make a value JSON-safe: dataclasses become dicts and NaN or infinity become null."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _print_json(payload: Any) -> None:
    print(json.dumps(_plain(payload), indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medeval", description="Evaluate language-model answers on medical questions."
    )
    parser.add_argument("--version", action="version", version=f"medeval {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_json(p: argparse.ArgumentParser) -> None:
        p.add_argument("--json", action="store_true", help="print machine-readable JSON")

    p = sub.add_parser("validate", help="check a dataset file")
    p.add_argument("data")
    add_json(p)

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
    add_json(p)

    p = sub.add_parser("report", help="print a Markdown report for a saved run")
    p.add_argument("run")
    p.add_argument("--out", help="write the report to a file instead of printing it")
    p.add_argument(
        "--ci", choices=["wilson", "bootstrap"], default="wilson", help="interval method"
    )
    add_json(p)

    p = sub.add_parser("compare", help="paired comparison of two saved runs")
    p.add_argument("run_a")
    p.add_argument("run_b")
    add_json(p)

    p = sub.add_parser(
        "compare-all", help="all pairwise comparisons of three or more runs, Holm-adjusted"
    )
    p.add_argument("runs", nargs="+")
    add_json(p)

    p = sub.add_parser("agreement", help="Cohen's kappa and Gwet's AC1 between two runs")
    p.add_argument("run_a")
    p.add_argument("run_b")
    add_json(p)

    p = sub.add_parser("rubric", help="score a free-text response against a rubric")
    p.add_argument("--rubric", required=True)
    p.add_argument("--response", required=True, help="text file containing the response")
    add_json(p)

    p = sub.add_parser(
        "contamination", help="check whether benchmark questions appear in a text corpus"
    )
    p.add_argument("--data", required=True)
    p.add_argument(
        "--corpus", required=True, nargs="+", help="files or folders (.txt, .md, .jsonl)"
    )
    p.add_argument("--ngram", type=int, default=DEFAULT_NGRAM, help="n-gram size in words")
    p.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="share of a question's n-grams found in the corpus that flags it",
    )
    add_json(p)

    p = sub.add_parser("doctor", help="check that this environment is ready to run medeval")
    p.add_argument("--data", help="also validate this dataset")
    add_json(p)
    return parser


def _cmd_validate(args: argparse.Namespace) -> int:
    questions = load_questions(args.data)
    specialties = sorted({q.specialty for q in questions})
    if args.json:
        _print_json({"ok": True, "questions": len(questions), "specialties": specialties})
    else:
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
    if args.json:
        _print_json({"model": model.name, "saved_to": args.out, "summary": s})
        return 0
    print(
        f"{model.name}: {s.correct}/{s.n} correct ({s.accuracy:.1%}, "
        f"95% CI {s.ci_low:.1%} to {s.ci_high:.1%}), {s.unanswered} unanswered. Saved to {args.out}"
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    run = load_run(args.run)
    if args.json:
        payload = {
            "model": run.model,
            "dataset": run.dataset,
            "created_at": run.created_at,
            "interval": args.ci,
            "overall": summarize(run.results, args.ci),
            "by_specialty": breakdown(run.results, "specialty", args.ci),
            "by_difficulty": breakdown(run.results, "difficulty", args.ci),
            "missed": [r.question_id for r in run.results if not r.correct],
        }
        if args.out:
            Path(args.out).write_text(
                json.dumps(_plain(payload), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"Report written to {args.out}")
        else:
            _print_json(payload)
        return 0
    text = render_markdown(run, args.ci)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Report written to {args.out}")
    else:
        print(text)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    a, b = load_run(args.run_a), load_run(args.run_b)
    result = paired_compare(a, b)
    if args.json:
        _print_json({"a": a.model, "b": b.model, "comparison": result})
    else:
        print(render_comparison(a, b, result))
    return 0


def _cmd_compare_all(args: argparse.Namespace) -> int:
    pairs = compare_all([load_run(path) for path in args.runs])
    if args.json:
        _print_json({"method": "holm", "pairs": pairs})
    else:
        print(render_family(pairs))
    return 0


def _cmd_agreement(args: argparse.Namespace) -> int:
    result = run_agreement(load_run(args.run_a), load_run(args.run_b))
    if args.json:
        _print_json(result)
        return 0
    print(f"shared questions: {result.shared}")
    print(f"percent agreement: {result.percent_agreement:.1%}")
    print(f"Cohen's kappa: {result.kappa:.3f} ({result.interpretation})")
    print(f"Gwet's AC1: {result.gwet_ac1:.3f}")
    return 0


def _cmd_rubric(args: argparse.Namespace) -> int:
    rubric = load_rubric(args.rubric)
    response = Path(args.response)
    if not response.is_file():
        raise RubricError(f"response file not found: {response}")
    result = score_response(response.read_text(encoding="utf-8"), rubric)
    if args.json:
        _print_json(result)
        return 0
    print(f"score: {result.score:.2f} ({result.earned:g}/{result.possible:g})")
    print(f"matched: {', '.join(result.matched) or '-'}")
    print(f"missed: {', '.join(result.missed) or '-'}")
    print(f"violations: {', '.join(result.violations) or '-'}")
    return 0


def _cmd_contamination(args: argparse.Namespace) -> int:
    questions = load_questions(args.data)
    texts, files = collect_corpus(args.corpus)
    report = scan(questions, texts, args.ngram, args.threshold, files)
    if args.json:
        _print_json(
            {
                "ngram": report.ngram,
                "threshold": report.threshold,
                "corpus_files": report.corpus_files,
                "corpus_tokens": report.corpus_tokens,
                "questions": len(report.checks),
                "flagged": report.flagged,
                "rate": report.rate,
                "checks": report.checks,
            }
        )
        return 0
    print(
        f"corpus: {report.corpus_files} file(s), {report.corpus_tokens} words; "
        f"{report.ngram}-gram check, flag at {report.threshold:.0%} overlap"
    )
    print(f"flagged: {report.flagged}/{len(report.checks)} ({report.rate:.1%})")
    for check in report.checks:
        if check.flagged:
            kind = "exact stem" if check.exact_stem else f"{check.overlap:.0%} overlap"
            print(f"  {check.question_id}: {kind}")
    print("Clean means 'not found in this corpus', not 'never seen by the model'.")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    checks = run_doctor(dataset=args.data)
    healthy = is_healthy(checks)
    if args.json:
        _print_json({"healthy": healthy, "checks": checks})
    else:
        for check in checks:
            print(f"[{check.status.upper():4}] {check.name}: {check.detail}")
        print("ready" if healthy else "not ready: fix the FAIL lines above")
    return 0 if healthy else 1


_COMMANDS = {
    "validate": _cmd_validate,
    "run": _cmd_run,
    "report": _cmd_report,
    "compare": _cmd_compare,
    "compare-all": _cmd_compare_all,
    "agreement": _cmd_agreement,
    "rubric": _cmd_rubric,
    "contamination": _cmd_contamination,
    "doctor": _cmd_doctor,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except _USER_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
