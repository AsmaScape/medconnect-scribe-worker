"""The evaluation tool (evaluation/): normalising, error rates, note and red-flag scoring, the case
files, and run -> score -> compare end to end with stand-in models (no models needed).

    python -m pytest tests

The check of the server's real red-flag rules runs when the backend sits next to this folder and
its packages are installed (it's skipped otherwise).
"""
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation import compare as compare_module  # noqa: E402
from evaluation import run as run_module  # noqa: E402
from evaluation import score as score_module  # noqa: E402
from evaluation.cases import CaseError, load_case, load_cases  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    asr_scores, edit_distance, fact_match, flag_scores, match_lines, note_scores, word_errors,
)
from evaluation.text import letters_by_script, normalise, numbers_in, words  # noqa: E402
from scribe.asr import Line  # noqa: E402
from scribe.audio import SAMPLE_RATE  # noqa: E402

EXAMPLE = ROOT / "evaluation" / "example"
BACKEND = ROOT.parent / "medconnect-backend"


# ---- normalising

def test_urdu_letters_written_with_arabic_code_points_count_as_the_same_word():
    assert normalise("كيا") == normalise("کیا")  # Arabic kaf + yeh vs Urdu keheh + yeh
    assert normalise("ه") == normalise("ہ")


def test_diacritics_tatweel_and_urdu_punctuation_are_ignored():
    assert normalise("دَرْد۔") == "درد"
    assert normalise("کیا؟ ہاں، ٹھیک") == "کیا ہاں ٹھیک"
    assert normalise("درــد") == "درد"


def test_digits_case_and_apostrophes():
    assert normalise("۵۰۰ MG") == "500 mg"
    assert normalise("Don't") == "dont"
    assert numbers_in("دوا ۲ بار، 500mg") == {"2", "500"}


def test_lenient_maps_roman_urdu_spellings_strict_does_not():
    assert words("Nahin, bohot dard", lenient=True) == ["nahi", "bohat", "dard"]
    assert words("Nahin, bohot dard") == ["nahin", "bohot", "dard"]


def test_script_counts():
    c = letters_by_script("दर्द درد pain")
    assert c["devanagari"] > 0 and c["arabic"] == 3 and c["latin"] == 4


# ---- error rates

def test_word_errors_counts_substitutions_deletions_insertions():
    assert word_errors("a b c d".split(), "a x c d e".split()) == {"ref": 4, "sub": 1, "del": 0, "ins": 1}
    assert word_errors("a b c".split(), "a c".split()) == {"ref": 3, "sub": 0, "del": 1, "ins": 0}
    assert word_errors([], "a".split()) == {"ref": 0, "sub": 0, "del": 0, "ins": 1}
    assert word_errors("a".split(), []) == {"ref": 1, "sub": 0, "del": 1, "ins": 0}


def _levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def test_character_distance_matches_the_textbook_algorithm():
    rng = random.Random(7)
    alphabet = "abcdeدردسینہ "
    for _ in range(200):
        a = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        b = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        assert edit_distance(a, b) == _levenshtein(a, b), (a, b)


# ---- speech to text

REF = [
    {"speaker": "doctor", "text": "Saans phoolti hai?", "start_ms": 0, "end_ms": 2000},
    {"speaker": "patient", "text": "Nahi, saans ki koi takleef nahi.", "start_ms": 2500, "end_ms": 5000},
]


def test_a_lost_negation_word_shows_in_negation_recall():
    hyp = [{"speaker": "doctor", "text": "Saans phoolti hai", "start_ms": 0, "end_ms": 2000},
           {"speaker": "patient", "text": "Saans ki koi takleef nahi", "start_ms": 2500, "end_ms": 5000}]
    s = asr_scores(REF, hyp)
    assert s["negation"] == {"found": 1, "total": 2, "recall": 0.5}
    assert s["all"]["del"] == 1 and s["all"]["wer"] == round(1 / 9, 4)
    assert s["per_speaker"]["doctor"]["wer"] == 0.0
    assert s["speaker_right"] == 1.0 and s["lines_where_nobody_spoke"] == 0


def test_invented_lines_hindi_script_and_wrong_speaker_are_measured():
    hyp = [{"speaker": "patient", "text": "साँस फूलती है", "start_ms": 0, "end_ms": 2000},
           {"speaker": "patient", "text": "Nahi saans ki koi takleef nahi", "start_ms": 2500, "end_ms": 5000},
           {"speaker": "patient", "text": "shukriya", "start_ms": 20000, "end_ms": 21000}]
    s = asr_scores(REF, hyp)
    # Hindi script over real speech isn't "invented"; "shukriya" in the silence is.
    assert s["lines_where_nobody_spoke"] == 1
    assert 0.15 < s["hindi_script_share"] < 0.5  # 11 of the 44 letters
    assert asr_scores(REF, REF)["hindi_script_share"] == 0.0
    # The doctor's words on the patient's channel (echo) are the wrong speaker.
    echo = [{"speaker": "patient", "text": "Saans phoolti hai", "start_ms": 0, "end_ms": 2000},
            {"speaker": "patient", "text": "Nahi saans ki koi takleef nahi", "start_ms": 2500, "end_ms": 5000}]
    assert asr_scores(REF, echo)["speaker_right"] == round(6 / 9, 4)


def test_drifting_time_stamps_dont_count_as_errors():
    # Whisper stretched the doctor's line over the patient's turn, and the lines come out in
    # another order: per-channel WER is still 0, and the speaker is still right.
    hyp = [{"speaker": "doctor", "text": "Saans phoolti hai", "start_ms": 0, "end_ms": 6000},
           {"speaker": "patient", "text": "Nahi saans ki koi takleef nahi", "start_ms": 0, "end_ms": 1000}]
    s = asr_scores(REF, hyp)
    assert s["all"]["wer"] == 0.0 and s["all"]["cer"] == 0.0
    assert s["speaker_right"] == 1.0 and s["lines_where_nobody_spoke"] == 0
    assert match_lines(REF, hyp) == [0, 1]
    # A line far from anything with those words isn't matched.
    far = [{"speaker": "doctor", "text": "Saans phoolti hai", "start_ms": 120000, "end_ms": 122000}]
    assert match_lines(REF, far) == [None]


def test_key_terms_and_untimed_references():
    ref = [{"speaker": "patient", "text": "Paracetamol aur heart attack", "start_ms": None, "end_ms": None}]
    hyp = [{"speaker": "unknown", "text": "Paracetamol aur heart", "start_ms": 0, "end_ms": 1000}]
    s = asr_scores(ref, hyp, ["paracetamol", "heart attack"])
    assert s["key_terms"]["found"] == 1 and s["key_terms"]["missed"] == ["heart attack"]
    assert "lines_where_nobody_spoke" not in s and s["per_speaker"] == {}


# ---- notes

def test_fact_match_needs_most_words_and_every_number():
    assert fact_match("Chest pain for two days", "Chest pain for 2 days.") == 1.0
    assert fact_match("Paracetamol 500 mg", "Takes paracetamol 250 mg") == 0.0
    assert 0 < fact_match("Pain worse climbing stairs", "Pain on stairs") < 1


SEGS = [{"seg_id": "S001", "speaker": "patient", "text": "Do din se seene mein dard hai"},
        {"seg_id": "S002", "speaker": "doctor", "text": "ECG karenge"}]


def test_note_lines_are_checked_against_what_they_cite():
    items = [
        {"field": "chief_complaint", "text": "Chest pain for 2 days.", "seg_ids": ["S001"]},  # "do din" says 2
        {"field": "plan", "text": "ECG.", "seg_ids": ["S001"]},  # plan citing only the patient
        {"field": "hpi", "text": "Pain for 3 days.", "seg_ids": ["S001"]},  # 3 wasn't said
        {"field": "medications", "text": "Aspirin.", "seg_ids": ["S009"]},  # no such line; field not discussed
        {"field": "allergies", "text": "None known.", "seg_ids": []},
    ]
    facts = [{"field": "chief_complaint", "fact": "Chest pain for two days", "critical": True},
             {"field": "plan", "fact": "ECG", "critical": False},
             {"field": "hpi", "fact": "Pain for two days", "critical": False}]
    n = note_scores(facts, items, SEGS)
    issues = {c["text"]: c["issues"] for c in n["checked"]}
    assert issues["Chest pain for 2 days."] == []
    assert issues["ECG."] == ["doctor-only field without a doctor line"]
    assert issues["Pain for 3 days."] == ["number not in the cited lines: 3"]
    assert issues["Aspirin."] == ["cites a line that doesn't exist"]
    assert issues["None known."] == ["no citation"]
    assert n["lines_in_fields_not_discussed"] == 2  # medications, allergies
    assert n["critical"] == 1 and n["critical_auto_found"] == 1
    assert n["auto_found"] == 3  # "Pain for two days" is matched by "Chest pain for 2 days." in another field


# ---- red flags

def test_flags_scored_per_category_with_traps_and_lines():
    labels = [{"category": "chest_pain", "context": "current", "seg_id": "S002"},
              {"category": "breathlessness", "context": "denied", "seg_id": "S006"},
              {"category": "self_harm", "context": "current", "seg_id": "S008"}]
    s = flag_scores(labels, {
        "rules": [{"category": "chest_pain", "seg_ids": ["S002"]}, {"category": "breathlessness", "seg_ids": ["S006"]}],
        "ai": [{"category": "chest_pain", "seg_ids": ["S011"]}, {"category": "seizure", "seg_ids": ["S003"]}],
    })
    assert s["rules"]["caught"] == ["chest_pain"] and s["rules"]["missed"] == ["self_harm"]
    assert s["rules"]["false_on_trap"] == ["breathlessness"] and s["rules"]["right_line"] == ["chest_pain"]
    assert s["ai"]["false_unlabelled"] == ["seizure"] and s["ai"]["right_line"] == []


# ---- case files

def test_the_example_case_loads():
    case = load_case(EXAMPLE / "case-001")
    assert case.condition == "mixed" and case.timed and len(case.transcript) == 12
    assert case.segments()[1]["seg_id"] == "S002" and case.segments()[1]["start_ms"] == 4000
    assert {f.context for f in case.flags} == {"current", "denied", "family", "hypothetical"}


def test_every_problem_in_a_case_is_reported_at_once(tmp_path):
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "case.json").write_text(json.dumps({
        "condition": "urdu",
        "audio": "missing.wav",
        "transcript": [{"speaker": "nurse", "text": "x", "start": 1}, {"speaker": "patient", "text": "", "start": 3, "end": 2}],
        "note": {"diagnosis": ["x"], "plan": [{"critical": True}]},
        "red_flags": [{"category": "chest_ache", "context": "now", "line": 9}],
    }), encoding="utf-8")
    with pytest.raises(CaseError) as e:
        load_case(folder, categories={"chest_pain"})
    text = str(e.value)
    for expected in ("condition must be", "missing.wav not found", "speaker must be doctor or patient", "empty text",
                     "ends before it starts", "unknown field 'diagnosis'", "needs a 'fact'", "unknown category 'chest_ache'",
                     "context must be one of", "line must be a transcript line number"):
        assert expected in text, expected


def test_load_cases_reports_duplicates_and_missing(tmp_path):
    for name in ("a", "b"):
        shutil.copytree(EXAMPLE / "case-001", tmp_path / name)
    with pytest.raises(CaseError, match="same id"):
        load_cases(tmp_path)
    with pytest.raises(CaseError, match="no case folders"):
        load_cases(tmp_path / "nothing")


# ---- live windows, as the worker transcribes during a call

class FakeSTT:
    """Returns one line per call covering the window it was given; records the windows."""

    def __init__(self):
        self.calls = []
        self.closed = False

    def transcribe(self, doctor, patient, stereo, *, offset_ms=0, languages=None):
        length = len(doctor) * 1000 // SAMPLE_RATE
        self.calls.append((offset_ms, offset_ms + length, languages is not None))
        return [Line("patient", offset_ms, offset_ms + max(length - 2000, 0), f"window {offset_ms}", "ur", -0.2, False)]

    def close(self):
        self.closed = True


def test_live_transcript_windows_then_the_rest():
    audio = np.zeros(SAMPLE_RATE * 70, dtype=np.float32)
    stt = FakeSTT()
    lines = run_module.live_transcript(stt, audio, audio, True)
    assert [c[:2] for c in stt.calls] == [(0, 30_000), (30_000, 60_000), (60_000, 70_000)]
    assert [c[2] for c in stt.calls] == [True, True, False]  # the end is transcribed without the language memory
    assert len(lines) == 3


# ---- run -> score -> compare

class FakeWriter:
    def __init__(self):
        self.closed = False

    def write(self, segments):
        ids = [s["seg_id"] for s in segments]
        return [
            {"field": "chief_complaint", "text": "Chest pain for 2 days, left side.", "seg_ids": ids[1:2]},
            {"field": "hpi", "text": "Worse on climbing stairs, better with rest.", "seg_ids": ids[3:4]},
            {"field": "medications", "text": "Paracetamol 500 mg when needed for headache.", "seg_ids": ids[7:8]},
            {"field": "plan", "text": "ECG today and blood test tomorrow.", "seg_ids": ids[10:11]},
            {"field": "allergies", "text": "Allergic to penicillin.", "seg_ids": ids[1:2]},
        ], []

    def close(self):
        self.closed = True


def fake_flags(writer, segments, categories):
    return [{"rule_id": "chest_pain", "category": categories.get("chest_pain", ""), "seg_ids": ["S002"], "labels": []},
            {"rule_id": "breathlessness", "category": "", "seg_ids": ["S006"], "labels": []}], []


def test_reference_run_scores_marks_and_compares(tmp_path):
    cases = load_cases(EXAMPLE)
    out = tmp_path / "run-a"
    writers = []

    def make_writer():
        writers.append(FakeWriter())
        return writers[-1]

    run_module.run(cases, out, transcript="reference", make_writer=make_writer, flagger=fake_flags, log=lambda *_: None)
    assert writers[0].closed
    result = json.loads((out / "cases" / "case-001.json").read_text(encoding="utf-8"))
    assert result["transcript_source"] == "reference" and len(result["items"]) == 5 and result["flags_done"]

    m = score_module.score(EXAMPLE, out)
    notes = m["groups"]["all"]["notes"]
    assert m["groups"]["all"]["asr"] is None  # nothing to score: the annotator's transcript was used
    assert notes["facts"] == 10 and notes["lines_in_fields_not_discussed"] == 1 and notes["person_marked_facts"] == 0
    ai = m["flags"]["ai"]
    assert ai["caught"] == 1 and ai["false_on_trap"] == 1 and ai["right_line"] == 1.0
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## Draft notes" in report and "## Red flags" in report and "not marked yet" in report

    # A person marks the sheets; scoring again uses the marks and keeps them.
    sheet = out / score_module.FACT_SHEET
    rows = list(csv.DictReader(sheet.open(encoding="utf-8-sig")))
    for r in rows:
        r["found_by_person"] = "yes" if r["found_automatically"] == "yes" else "no"
    rows[0]["found_by_person"] = "partly"
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=score_module.FACT_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    m2 = score_module.score(EXAMPLE, out)
    assert m2["groups"]["all"]["notes"]["person_marked_facts"] == 10
    assert m2["groups"]["all"]["notes"]["person_recall"] is not None
    again = list(csv.DictReader(sheet.open(encoding="utf-8-sig")))
    assert again[0]["found_by_person"] == "partly"

    # A second run with another setting, then the two compared.
    out_b = tmp_path / "run-b"
    run_module.run(cases, out_b, transcript="reference", stages=["notes"], make_writer=FakeWriter, log=lambda *_: None)
    score_module.score(EXAMPLE, out_b)
    a = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    b = json.loads((out_b / "metrics.json").read_text(encoding="utf-8"))
    rows = compare_module.compare(a, b)
    assert any(label.startswith("Notes: facts found") for label, *_ in rows)


def test_a_run_resumes_and_refuses_other_settings(tmp_path, monkeypatch):
    cases = load_cases(EXAMPLE)
    out = tmp_path / "run"
    made = []
    monkeypatch.setattr(run_module, "transcribe_case",
                        lambda stt, case, mode: (case.segments(), {"audio_s": 44.0, "stereo": True, "speech_to_text_s": 11.0,
                                                                   "speech_x_real_time": 0.25}))

    def make_stt():
        made.append(FakeSTT())
        return made[-1]

    cases[0].audio = EXAMPLE / "case-001" / "case.json"  # (any file: transcribe_case is replaced)
    run_module.run(cases, out, stages=["asr"], make_stt=make_stt, log=lambda *_: None)
    assert len(made) == 1 and made[0].closed
    run_module.run(cases, out, stages=["asr"], make_stt=make_stt, log=lambda *_: None)
    assert len(made) == 1  # nothing left to do: the speech model isn't even loaded
    with pytest.raises(SystemExit, match="other settings"):
        run_module.run(cases, out, stages=["asr"], asr_mode="whole", make_stt=make_stt, log=lambda *_: None)

    m = score_module.score(EXAMPLE, out)
    asr = m["groups"]["all"]["asr"]
    assert asr["wer"] == 0.0 and asr["negation_recall"] == 1.0 and asr["lines_where_nobody_spoke"] == 0
    assert m["speed"]["speech_x_real_time_median"] == 0.25


def test_the_server_rules_score_the_example():
    try:
        engine = score_module.RulesEngine(BACKEND)
    except SystemExit as e:
        pytest.skip(f"backend rules not available here: {e}")
    case = load_case(EXAMPLE / "case-001", engine.categories())
    flags = engine.flags(case.segments())
    assert "chest_pain" in {f["category"] for f in flags}
    assert "breathlessness" not in {f["category"] for f in flags}  # "Nahi, saans ki koi takleef nahi"


def test_the_server_medicine_and_number_check_is_counted(tmp_path):
    try:
        engine = score_module.RulesEngine(BACKEND)
    except SystemExit as e:
        pytest.skip(f"backend rules not available here: {e}")
    if engine.scribe_check is None:
        pytest.skip("this backend has no medicine / number check")
    assert engine.unverified("Amoxicillin 500 mg.", ["Paracetamol le lein."]) == ["500 mg", "Amoxicillin"]
    case = load_case(EXAMPLE / "case-001")
    out = tmp_path / "run"

    class Writer:
        def write(self, segments):
            return [{"field": "medications", "text": "Paracetamol 500 mg when he has a headache.", "seg_ids": ["S008"]},
                    {"field": "plan", "text": "Amoxicillin 500 mg three times a day.", "seg_ids": ["S011"]}], []  # not said

        def close(self):
            pass

    run_module.run([case], out, transcript="reference", stages=["notes"], make_writer=Writer, log=lambda *_: None)
    m = score_module.score(EXAMPLE, out, BACKEND)
    assert m["groups"]["all"]["notes"]["lines_server_warns"] == 1
    sheet = (out / score_module.LINE_SHEET).read_text(encoding="utf-8-sig")
    assert "server warns: 500 mg, 3, Amoxicillin" in sheet
