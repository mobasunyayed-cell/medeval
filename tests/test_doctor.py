from pathlib import Path

from medeval.doctor import is_healthy, run_doctor

DATA = str(Path(__file__).resolve().parent.parent / "data" / "sample_mcq.jsonl")


def by_name(checks):
    return {c.name: c for c in checks}


def test_doctor_never_leaks_the_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value-123")
    checks = run_doctor()
    assert by_name(checks)["ANTHROPIC_API_KEY"].detail == "set"
    assert "sk-secret" not in " ".join(c.detail for c in checks)


def test_missing_key_is_a_warning_not_a_failure(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    checks = run_doctor()
    assert by_name(checks)["ANTHROPIC_API_KEY"].status == "warn"
    assert is_healthy(checks)


def test_dataset_check(tmp_path):
    assert by_name(run_doctor(dataset=DATA))["dataset"].status == "ok"
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    checks = run_doctor(dataset=str(bad))
    assert by_name(checks)["dataset"].status == "fail" and not is_healthy(checks)


def test_unwritable_folder_fails(tmp_path):
    checks = run_doctor(workdir=str(tmp_path / "does-not-exist"))
    assert by_name(checks)["output folder"].status == "fail"
