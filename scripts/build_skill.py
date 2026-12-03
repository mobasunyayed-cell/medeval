#!/usr/bin/env python3
"""Build a lightweight zip of the medeval skill for sharing.

The zip holds the SKILL.md, its references, the package source, a sample dataset and the
licence. It leaves out .git, caches, saved runs, virtual environments and binaries.

    python scripts/build_skill.py                  # full package
    python scripts/build_skill.py --no-anthropic   # same, without the Anthropic provider
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_PARTS = {"__pycache__", ".git", "runs", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".so", ".png", ".jpg", ".zip", ".whl"}

INCLUDE = [
    ("skill/SKILL.md", "SKILL.md"),
    ("LICENSE", "LICENSE"),
    ("pyproject.toml", "pyproject.toml"),
    ("README.md", "README.md"),
    ("data/sample_mcq.jsonl", "data/sample_mcq.jsonl"),
]


def strip_anthropic(models_source: str) -> str:
    """Remove the Anthropic provider (class and spec branch) from models.py text."""
    without_class = re.sub(
        r"class AnthropicModel:.*?(?=\ndef make_model)", "", models_source, flags=re.S
    )
    return re.sub(r'    if kind == "anthropic":\n(?:        .*\n)+', "", without_class)


def files_to_pack(root: Path) -> list[tuple[Path, str]]:
    pairs = [(root / src, dest) for src, dest in INCLUDE]
    for base, dest_base in (("skill/references", "references"), ("src/medeval", "src/medeval")):
        for path in sorted((root / base).rglob("*")):
            if not path.is_file():
                continue
            if SKIP_PARTS & set(path.parts) or path.suffix in SKIP_SUFFIXES:
                continue
            pairs.append((path, f"{dest_base}/{path.relative_to(root / base).as_posix()}"))
    return pairs


def build(out: Path, no_anthropic: bool = False, root: Path = ROOT) -> list[str]:
    names: list[str] = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, dest in files_to_pack(root):
            if not path.is_file():
                raise FileNotFoundError(path)
            data = path.read_bytes()
            if no_anthropic and dest == "src/medeval/models.py":
                data = strip_anthropic(data.decode("utf-8")).encode("utf-8")
            archive.writestr(dest, data)
            names.append(dest)
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="medeval-skill.zip")
    parser.add_argument("--no-anthropic", action="store_true", help="leave out the API provider")
    args = parser.parse_args(argv)
    names = build(Path(args.out), args.no_anthropic)
    size = Path(args.out).stat().st_size
    print(f"wrote {args.out}: {len(names)} files, {size / 1024:.0f} KiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
