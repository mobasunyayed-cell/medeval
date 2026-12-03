import json

import pytest

from medeval.contamination import ContaminationError, collect_corpus, scan
from medeval.dataset import Question
from medeval.textnorm import normalize_text


def q(qid, text, options=None):
    options = options or {"A": "alpha", "B": "beta"}
    return Question(qid, text, options, "A")


STEM = "A 45 year old man presents with crushing chest pain radiating to the left arm and sweating"


def test_normalize_ignores_case_punctuation_and_spacing():
    assert normalize_text("Chest-pain,  RADIATING!") == normalize_text("chest pain radiating")


def test_normalize_folds_arabic_variants_and_diacritics():
    assert normalize_text("إِلتهاب الرِّئة") == normalize_text("التهاب الرئه")


def test_exact_stem_found_even_with_different_formatting():
    corpus = ["Some intro. " + STEM.upper() + "?? More text after."]
    report = scan([q("q1", STEM)], corpus)
    assert report.checks[0].exact_stem and report.checks[0].flagged
    assert report.flagged == 1 and report.rate == 1.0


def test_unrelated_question_is_not_flagged():
    report = scan([q("q1", STEM)], ["The kidney filters blood and produces urine every day."])
    check = report.checks[0]
    assert not check.exact_stem and check.overlap == 0.0 and not check.flagged


def test_partial_overlap_flags_by_threshold():
    corpus = [" ".join(STEM.split()[:14]) + " completely different ending here"]
    long_q = q("q1", STEM + " what is the most likely diagnosis in this patient today")
    loose = scan([long_q], corpus, ngram=5, threshold=0.2)
    strict = scan([long_q], corpus, ngram=5, threshold=0.99)
    assert loose.checks[0].flagged and not strict.checks[0].flagged
    assert 0.0 < loose.checks[0].overlap < 1.0


def test_short_question_without_ngrams_relies_on_exact_stem_only():
    report = scan([q("q1", "Define sepsis")], ["define sepsis in one line"], ngram=13)
    assert report.checks[0].overlap == 0.0 and report.checks[0].exact_stem


def test_scan_validates_settings():
    with pytest.raises(ContaminationError):
        scan([q("q1", STEM)], ["x"], ngram=1)
    with pytest.raises(ContaminationError):
        scan([q("q1", STEM)], ["x"], threshold=0)


def test_collect_corpus_reads_txt_jsonl_and_folders(tmp_path):
    (tmp_path / "a.txt").write_text("plain text file", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.jsonl").write_text(
        json.dumps({"id": 1, "text": "first record", "meta": {"note": "nested string"}})
        + "\nnot json at all\n",
        encoding="utf-8",
    )
    (sub / "ignored.png").write_bytes(b"\x89PNG")
    texts, files = collect_corpus([tmp_path])
    assert files == 2
    joined = " | ".join(texts)
    assert "plain text file" in joined and "nested string" in joined and "not json at all" in joined


def test_collect_corpus_errors(tmp_path):
    with pytest.raises(ContaminationError):
        collect_corpus([tmp_path / "missing.txt"])
    with pytest.raises(ContaminationError):
        collect_corpus([tmp_path])  # an empty folder
