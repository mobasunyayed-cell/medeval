"""Environment check: is medeval ready to run here? Never prints secret values."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

from medeval import __version__
from medeval.dataset import DatasetError, load_questions


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # "ok", "warn" or "fail"
    detail: str


def run_doctor(dataset: str | None = None, workdir: str | None = None) -> list[Check]:
    """Run every check. Only "fail" blocks a run; "warn" is information."""
    checks = [
        Check("medeval", "ok", __version__),
        Check(
            "python",
            "ok" if sys.version_info >= (3, 10) else "fail",
            f"{platform.python_version()} (needs 3.10 or newer)",
        ),
    ]

    try:
        version = importlib.metadata.version("anthropic")
        checks.append(Check("anthropic package", "ok", f"installed ({version})"))
    except importlib.metadata.PackageNotFoundError:
        checks.append(
            Check(
                "anthropic package",
                "warn",
                "not installed; only needed for anthropic: models "
                "(pip install 'medeval[anthropic]')",
            )
        )

    # Report only whether the variable exists. The value is never read into output.
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    checks.append(
        Check(
            "ANTHROPIC_API_KEY",
            "ok" if has_key else "warn",
            "set" if has_key else "not set; only needed for anthropic: models",
        )
    )

    folder = Path(workdir) if workdir else Path.cwd()
    writable = folder.is_dir() and os.access(folder, os.W_OK)
    checks.append(
        Check(
            "output folder",
            "ok" if writable else "fail",
            f"{folder} is writable" if writable else f"{folder} is not writable",
        )
    )

    if dataset is not None:
        try:
            questions = load_questions(dataset)
            checks.append(Check("dataset", "ok", f"{len(questions)} valid questions"))
        except DatasetError as exc:
            checks.append(Check("dataset", "fail", str(exc)))
    return checks


def is_healthy(checks: list[Check]) -> bool:
    return all(c.status != "fail" for c in checks)
