import random

import pytest

from medeval.cli import main
from medeval.compare import CompareError
from medeval.robustness import analyze_flips, paired_difference_interval
from medeval.runner import Result, Run, save_run


def make(name, answers, gold="A"):
    """answers maps question id to the chosen letter (None = unanswered)."""
    results = [
        Result(qid, "pharmacology", "medium", gold, pred, pred == gold, "")
        for qid, pred in answers.items()
    ]
    return Run(model=name, dataset="d", created_at="t", results=results)


def test_counts_and_direction_of_flips():
    base = make("base", {"1": "A", "2": "A", "3": "B", "4": "B", "5": "A"})
    var = make("var", {"1": "A", "2": "B", "3": "A", "4": "C", "5": "A"})
    result = analyze_flips(base, var)
    assert (result.both_correct, result.harmful, result.helpful, result.both_wrong) == (2, 1, 1, 1)
    assert result.answer_changed == 3  # questions 2, 3 and 4
    assert result.flip_rate == pytest.approx(0.6)
    assert result.baseline_accuracy == pytest.approx(0.6)
    assert result.variant_accuracy == pytest.approx(0.6)
    assert result.difference == 0.0
    assert result.p_value == 1.0


def test_unanswered_counts_as_a_changed_answer_and_as_wrong():
    base = make("base", {"1": "A", "2": "A"})
    var = make("var", {"1": None, "2": "A"})
    result = analyze_flips(base, var)
    assert result.harmful == 1
    assert result.answer_changed == 1


def test_a_clear_drop_is_significant_and_the_interval_excludes_zero():
    ids = [str(i) for i in range(100)]
    base = make("base", {i: "A" for i in ids})
    var = make("var", {i: ("B" if int(i) < 20 else "A") for i in ids})
    result = analyze_flips(base, var)
    assert result.harmful == 20 and result.helpful == 0
    assert result.difference == pytest.approx(-0.20)
    assert result.p_value < 0.001
    assert result.ci_high < 0


def test_runs_must_overlap_and_agree_on_the_gold_answer():
    with pytest.raises(CompareError, match="share no question ids"):
        analyze_flips(make("a", {"1": "A"}), make("b", {"2": "A"}))
    with pytest.raises(CompareError, match="different gold"):
        analyze_flips(make("a", {"1": "A"}, gold="A"), make("b", {"1": "B"}, gold="B"))


def test_interval_never_collapses_when_there_are_no_disagreements():
    low, high = paired_difference_interval(80, 0, 0, 20)
    assert low < 0 < high  # a plain Wald interval would have zero width here


def test_interval_stays_inside_minus_one_and_one():
    low, high = paired_difference_interval(0, 50, 0, 0)
    assert -1.0 <= low <= high <= 1.0
    with pytest.raises(ValueError, match="negative"):
        paired_difference_interval(1, -1, 0, 0)


@pytest.mark.parametrize("p10, p01", [(0.03, 0.03), (0.02, 0.08), (0.05, 0.05), (0.01, 0.06)])
def test_interval_coverage_is_close_to_nominal(p10, p01):
    """Simulate paired answers with a known true difference and count how often it is covered."""
    rng = random.Random(3)
    n, trials, covered = 200, 1500, 0
    true = p01 - p10
    for _ in range(trials):
        cells = [0, 0, 0, 0]  # both right, harmful, helpful, both wrong
        for _ in range(n):
            u = rng.random()
            if u < p10:
                cells[1] += 1
            elif u < p10 + p01:
                cells[2] += 1
            elif u < p10 + p01 + 0.5:
                cells[0] += 1
            else:
                cells[3] += 1
        low, high = paired_difference_interval(*cells)
        covered += low <= true <= high
    assert 0.925 <= covered / trials <= 0.985


def test_flips_command(tmp_path, capsys):
    base = make("base", {"1": "A", "2": "A", "3": "A"})
    var = make("var", {"1": "A", "2": "B", "3": "A"})
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    save_run(str(a), base)
    save_run(str(b), var)
    assert main(["flips", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "Harmful flips (right, then wrong): 1" in out
    assert "Answers that changed: 1 (33.3%)" in out


def test_planning_commands(capsys):
    assert main(["power", "--n", "300", "--a-only", "0.08", "--b-only", "0.03"]) == 0
    assert "power: 69.9%" in capsys.readouterr().out
    assert main(["sample-size", "--a-only", "0.07", "--b-only", "0.02"]) == 0
    assert "303 paired questions" in capsys.readouterr().out
    assert main(["mdd", "--n", "300", "--discordance", "0.1"]) == 0
    assert "5.3%" in capsys.readouterr().out
    assert main(["adjust", "0.01", "0.04", "0.03", "--method", "holm"]) == 0
    assert "| 0.04 | 0.06 |" in capsys.readouterr().out


def test_planning_commands_report_user_errors(capsys):
    assert main(["sample-size", "--a-only", "0.05", "--b-only", "0.05"]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["adjust", "1.5"]) == 2
    assert main(["power", "--n", "0", "--a-only", "0.1", "--b-only", "0.1"]) == 2
