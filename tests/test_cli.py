import runpy
from pathlib import Path

import pytest

from medeval.cli import main

ROOT = Path(__file__).resolve().parent.parent
DATA = str(ROOT / "data" / "sample_mcq.jsonl")


def test_validate(capsys):
    assert main(["validate", DATA]) == 0
    assert "OK: 24 questions" in capsys.readouterr().out


def test_run_report_compare_flow(tmp_path, capsys):
    a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    assert main(["run", "--data", DATA, "--model", "simulated:1.0", "--out", a]) == 0
    assert "24/24 correct" in capsys.readouterr().out
    assert main(["run", "--data", DATA, "--model", "random:3", "--out", b, "--limit", "12"]) == 0
    capsys.readouterr()

    assert main(["report", a]) == 0
    assert "# Evaluation report: simulated:1" in capsys.readouterr().out

    out = tmp_path / "report.md"
    assert main(["report", a, "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Evaluation report")

    assert main(["compare", a, b]) == 0
    assert "Shared questions: 12" in capsys.readouterr().out


def test_replay_model_through_cli(tmp_path, capsys):
    replay = str(ROOT / "examples" / "replay_answers.jsonl")
    # the replay file only has 3 answers, the rest become recorded errors
    out = str(tmp_path / "r.json")
    assert main(["run", "--data", DATA, "--model", f"replay:{replay}", "--out", out]) == 0
    assert "3/24 correct" in capsys.readouterr().out


def test_rubric_command(capsys):
    args = [
        "rubric",
        "--rubric",
        str(ROOT / "examples" / "rubric_anaphylaxis.json"),
        "--response",
        str(ROOT / "examples" / "rubric_response_good.txt"),
    ]
    assert main(args) == 0
    assert "score: 1.00" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["validate", "missing.jsonl"],
        ["run", "--data", DATA, "--model", "bogus", "--out", "x.json"],
        ["run", "--data", DATA, "--model", "random", "--out", "x.json", "--limit", "0"],
        ["report", "missing.json"],
        ["compare", "a.json", "b.json"],
        ["rubric", "--rubric", "nope.json", "--response", "nope.txt"],
    ],
)
def test_user_errors_return_exit_code_2(argv, capsys):
    assert main(argv) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_rubric_missing_response_file(capsys):
    rubric = str(ROOT / "examples" / "rubric_anaphylaxis.json")
    assert main(["rubric", "--rubric", rubric, "--response", "nope.txt"]) == 2
    assert "response file not found" in capsys.readouterr().err


def test_module_entry_point_requires_a_command(capsys):
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("medeval", run_name="__main__", alter_sys=True)
    assert exc.value.code == 2  # argparse: a subcommand is required


def test_run_with_workers_retries_and_checkpoint_resumes(tmp_path, capsys):
    out, ck = str(tmp_path / "r.json"), str(tmp_path / "ck.jsonl")
    base = ["run", "--data", DATA, "--model", "simulated:1.0", "--out", out]
    assert (
        main([*base, "--workers", "3", "--retries", "2", "--backoff", "0", "--checkpoint", ck]) == 0
    )
    assert "24/24 correct" in capsys.readouterr().out
    assert main([*base, "--checkpoint", ck]) == 0  # second run reuses every answer
    captured = capsys.readouterr()
    assert "resuming from checkpoint" in captured.err and "24/24 correct" in captured.out


@pytest.mark.parametrize("flag", [["--workers", "0"], ["--retries", "-1"], ["--backoff", "-1"]])
def test_run_rejects_bad_resilience_settings(flag, tmp_path, capsys):
    argv = ["run", "--data", DATA, "--model", "random", "--out", str(tmp_path / "x.json"), *flag]
    assert main(argv) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_report_bootstrap_and_agreement(tmp_path, capsys):
    a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    main(["run", "--data", DATA, "--model", "simulated:0.9", "--out", a])
    main(["run", "--data", DATA, "--model", "simulated:0.6", "--out", b])
    capsys.readouterr()

    assert main(["report", a, "--ci", "bootstrap"]) == 0
    assert "95% CI (bootstrap)" in capsys.readouterr().out

    assert main(["agreement", a, b]) == 0
    out = capsys.readouterr().out
    assert "shared questions: 24" in out and "Cohen's kappa:" in out
    assert main(["agreement", a, str(tmp_path / "missing.json")]) == 2


def _three_runs(tmp_path):
    paths = []
    for name in ("simulated:1.0", "simulated:0.5", "random:1"):
        out = str(tmp_path / (name.replace(":", "_") + ".json"))
        assert main(["run", "--data", DATA, "--model", name, "--out", out]) == 0
        paths.append(out)
    return paths


def test_json_output_is_valid_json_without_nan(tmp_path, capsys):
    import json

    a, b, _ = _three_runs(tmp_path)
    capsys.readouterr()
    for argv in (
        ["validate", DATA, "--json"],
        ["report", a, "--json"],
        ["compare", a, b, "--json"],
        ["agreement", a, b, "--json"],
        ["doctor", "--json"],
    ):
        assert main(argv) == 0, argv
        json.loads(capsys.readouterr().out)  # parses, so no bare NaN either
    assert main(["run", "--data", DATA, "--model", "simulated:1.0", "--out", a, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["correct"] == 24


def test_compare_all_applies_holm(tmp_path, capsys):
    import json

    paths = _three_runs(tmp_path)
    capsys.readouterr()
    assert main(["compare-all", *paths, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["method"] == "holm" and len(data["pairs"]) == 3
    assert all(p["p_adjusted"] >= p["comparison"]["p_value"] for p in data["pairs"])
    assert main(["compare-all", *paths]) == 0
    assert "Holm" in capsys.readouterr().out


def test_compare_all_needs_three_runs(tmp_path, capsys):
    a, b, _ = _three_runs(tmp_path)
    capsys.readouterr()
    assert main(["compare-all", a, b]) == 2
    assert "at least three" in capsys.readouterr().err


def test_contamination_command(tmp_path, capsys):
    import json

    text = Path(DATA).read_text(encoding="utf-8")
    lines = [ln for ln in text.split("\n") if ln.strip() and not ln.startswith("#")]
    first = json.loads(lines[0])
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("noise\n" + first["question"] + "\n", encoding="utf-8")
    assert main(["contamination", "--data", DATA, "--corpus", str(corpus)]) == 0
    assert "flagged: 1/24" in capsys.readouterr().out
    assert main(["contamination", "--data", DATA, "--corpus", str(corpus), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["flagged"] == 1
    assert main(["contamination", "--data", DATA, "--corpus", "nope.txt"]) == 2


def test_doctor_exit_code_reflects_health(capsys):
    assert main(["doctor", "--data", DATA]) == 0
    assert "ready" in capsys.readouterr().out
    assert main(["doctor", "--data", "missing.jsonl"]) == 1
