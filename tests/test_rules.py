"""The red-flag rules on English, Urdu-script and Roman-Urdu lines (run: python -m pytest tests).

Each context cue has a case in each language. These cases use the starter rule list; when the
clinical supervisor changes it, update the cases with them.
"""
import pytest

from scribe.rules import RuleEngine, normalise

engine = RuleEngine()


def lines(*spoken):
    """("patient", "text"), ("doctor", "text"), … -> transcript segments 5 s apart."""
    return [
        {"seg_id": f"S{i + 1:03d}", "speaker": who, "start_ms": i * 5000, "text": text}
        for i, (who, text) in enumerate(spoken)
    ]


def found(*spoken):
    return [(f.rule_id, f.seg_ids, f.labels) for f in engine.find(lines(*spoken))]


@pytest.mark.parametrize("text", [
    "I have chest pain since morning.",
    "Mujhe seene mein dard ho raha hai.",
    "مجھے سینے میں درد ہو رہا ہے۔",
])
def test_patient_statement_is_flagged(text):
    assert found(("patient", text)) == [("chest_pain", ["S001"], [])]


@pytest.mark.parametrize("text", [
    "No chest pain at all.",
    "I don't have chest pain.",
    "Seene mein dard nahi hai.",
    "Seene me dard bilkul nahi.",
    "سینے میں درد نہیں ہے۔",
])
def test_denied_is_not_flagged(text):
    assert found(("patient", text)) == []


@pytest.mark.parametrize("text", [
    "If you get chest pain, come to the hospital.",
    "Agar seene mein dard ho to foran aayen.",
    "اگر سینے میں درد ہو تو فوراً آئیں۔",
])
def test_hypothetical_is_not_flagged(text):
    assert found(("patient", text)) == []


def test_negation_reaches_only_its_clause():
    # "no fever, but chest pain": the "no" doesn't cancel the chest pain.
    assert found(("patient", "No fever, but I have chest pain.")) == [("chest_pain", ["S001"], [])]
    assert found(("patient", "Bukhar nahi lekin seene mein dard hai.")) == [("chest_pain", ["S001"], [])]
    assert found(("patient", "بخار نہیں لیکن سینے میں درد ہے۔")) == [("chest_pain", ["S001"], [])]


def test_tag_na_does_not_hide_a_complaint():
    assert found(("patient", "Seene mein dard hai na, kal se.")) == [("chest_pain", ["S001"], [])]


@pytest.mark.parametrize("text,label", [
    ("Maybe it was chest pain, I'm not sure.", "uncertain"),
    ("Shayad seene mein dard tha.", "uncertain"),
    ("شاید سینے میں درد تھا۔", "uncertain"),
    ("I had chest pain last year.", "past"),
    ("Pichle saal seene mein dard hua tha.", "past"),
    ("پچھلے سال سینے میں درد ہوا تھا۔", "past"),
    ("My father had chest pain.", "family"),
    ("Abbu ko seene mein dard hota tha.", "family"),
    ("ابو کو سینے میں درد ہوتا تھا۔", "family"),
])
def test_labels(text, label):
    result = found(("patient", text))
    assert len(result) == 1 and label in result[0][2], result


def test_doctor_question_answered_yes():
    assert found(("doctor", "Seene mein dard hai?"), ("patient", "Ji haan, kal se.")) == [
        ("chest_pain", ["S001", "S002"], [])
    ]
    assert found(("doctor", "Any chest pain?"), ("patient", "Yes, a little.")) == [("chest_pain", ["S001", "S002"], [])]


def test_doctor_question_answered_no():
    assert found(("doctor", "Seene mein dard hai?"), ("patient", "Ji nahi.")) == []
    assert found(("doctor", "Any chest pain?"), ("patient", "No.")) == []


def test_doctor_question_with_no_answer():
    assert found(("doctor", "Any chest pain?"), ("doctor", "And your sleep?")) == []


def test_question_and_answer_both_mentioning_it_make_one_flag():
    assert found(("doctor", "Seene mein dard hai?"), ("patient", "Haan, seene mein dard ho raha hai.")) == [
        ("chest_pain", ["S001", "S002"], [])
    ]


def test_several_rules_in_one_line():
    result = found(("patient", "I have chest pain and I'm short of breath."))
    assert {r[0] for r in result} == {"chest_pain", "breathlessness"}


def test_whole_words_only():
    # "fitness" or "confusingly" shouldn't match; nor should a term inside another word.
    assert found(("patient", "I do fitness training and explained it confusingly.")) == []


def test_normalise_unifies_urdu_letters_and_drops_diacritics():
    assert normalise("سينے ميں درد") == normalise("سینے میں درد")  # Arabic yeh -> Urdu yeh
    assert normalise("دَرد") == "درد"


def test_rules_version():
    assert engine.version


def test_breathlessness_with_a_word_between():
    assert [f[0] for f in found(("patient", "Seerhiyan charhne se saans bhi phoolti hai."))] == ["breathlessness"]
