"""Detect benchmark questions that may already exist in a model's training data.

If a test question appears in a public corpus, a high score can mean memorisation rather than
medical knowledge. This module compares each question with text you supply (a training-data
sample, a scraped question bank, a public benchmark) and reports two signals:

* ``exact_stem``: the whole question stem occurs verbatim in the corpus (after normalising
  case, punctuation and Arabic spelling variants).
* ``overlap``: the fraction of the question's n-grams (default 13 words) found in the corpus.

It can only find overlap with the text you give it. A clean result means "not found in this
corpus", never "the model has not seen it".
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medeval.dataset import Question
from medeval.textnorm import normalize_text, tokenize

DEFAULT_NGRAM = 13
DEFAULT_THRESHOLD = 0.5
_CORPUS_SUFFIXES = {".txt", ".md", ".jsonl"}


class ContaminationError(ValueError):
    """Raised when the corpus cannot be read or the settings are invalid."""


@dataclass(frozen=True)
class QuestionCheck:
    question_id: str
    exact_stem: bool
    overlap: float
    flagged: bool


@dataclass(frozen=True)
class ContaminationReport:
    ngram: int
    threshold: float
    corpus_files: int
    corpus_tokens: int
    checks: list[QuestionCheck]

    @property
    def flagged(self) -> int:
        return sum(c.flagged for c in self.checks)

    @property
    def rate(self) -> float:
        return self.flagged / len(self.checks) if self.checks else 0.0


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _read_texts(path: Path) -> Iterator[str]:
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ContaminationError(f"cannot read corpus file {path}: {exc}") from exc
    if path.suffix == ".jsonl":
        for line in raw.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                yield from _strings(json.loads(line))
            except json.JSONDecodeError:
                yield line
    else:
        yield raw


def collect_corpus(paths: Iterable[str | Path]) -> tuple[list[str], int]:
    """Read corpus files (.txt, .md, .jsonl) or folders of them. Returns (texts, file count)."""
    files: list[Path] = []
    for item in paths:
        path = Path(item)
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.suffix in _CORPUS_SUFFIXES)
        elif path.is_file():
            files.append(path)
        else:
            raise ContaminationError(f"corpus path not found: {path}")
    if not files:
        raise ContaminationError("no corpus files found (use .txt, .md or .jsonl)")
    texts: list[str] = []
    for file in files:
        texts.extend(_read_texts(file))
    return texts, len(files)


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def scan(
    questions: list[Question],
    corpus: list[str],
    ngram: int = DEFAULT_NGRAM,
    threshold: float = DEFAULT_THRESHOLD,
    corpus_files: int = 1,
) -> ContaminationReport:
    """Check every question against the corpus texts."""
    if ngram < 2:
        raise ContaminationError("ngram must be at least 2")
    if not 0.0 < threshold <= 1.0:
        raise ContaminationError("threshold must be in (0, 1]")

    haystacks = [normalize_text(text) for text in corpus]
    padded = [f" {h} " for h in haystacks]
    corpus_grams: set[tuple[str, ...]] = set()
    corpus_tokens = 0
    for h in haystacks:
        tokens = h.split()
        corpus_tokens += len(tokens)
        corpus_grams |= _ngrams(tokens, ngram)

    checks: list[QuestionCheck] = []
    for q in questions:
        stem = normalize_text(q.question)
        exact = bool(stem) and any(f" {stem} " in h for h in padded)
        grams = _ngrams(tokenize(q.question + " " + " ".join(q.options.values())), ngram)
        overlap = len(grams & corpus_grams) / len(grams) if grams else 0.0
        checks.append(QuestionCheck(q.id, exact, overlap, exact or overlap >= threshold))
    return ContaminationReport(ngram, threshold, corpus_files, corpus_tokens, checks)
