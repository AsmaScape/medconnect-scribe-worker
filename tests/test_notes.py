"""The note writer's plumbing, without a model: its context setting, how a long transcript is
split into overlapping parts, how repeated lines are merged, and repeated red flags."""
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scribe import notes  # noqa: E402
from scribe.notes import NoteWriter, _merge, split_parts, suggest_flags  # noqa: E402


def _segs(n):
    return [{"seg_id": f"S{i:03d}", "speaker": "patient" if i % 2 else "doctor", "text": f"line {i}"}
            for i in range(1, n + 1)]


class FakeLlama:
    made: list[dict] = []

    def __init__(self, **kw):
        FakeLlama.made.append(kw)

    def tokenize(self, data, add_bos=False):
        return data.split()


def test_the_context_size_is_read_when_the_model_loads_not_at_import(monkeypatch):
    # The worker imports this module before it reads .env: the setting must still apply.
    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    monkeypatch.setenv("NOTE_CONTEXT", "3000")
    writer = NoteWriter("model.gguf", 2)
    assert writer.context == 3000 and FakeLlama.made[-1]["n_ctx"] == 3000
    monkeypatch.delenv("NOTE_CONTEXT")
    assert NoteWriter("model.gguf", 2).context == notes.DEFAULT_CONTEXT == 4096
    assert NoteWriter("model.gguf", 2, context=2048).context == 2048


def test_a_transcript_that_fits_is_one_part():
    segs = _segs(10)
    assert split_parts([10] * 10, segs, 1000) == [segs]


def test_long_transcripts_are_split_into_overlapping_parts():
    segs = _segs(40)
    parts = split_parts([10] * 40, segs, 100)  # 10 lines a part, overlap 15 tokens = 1 line
    assert all(sum(10 for _ in p) <= 100 for p in parts)
    assert parts[0][-1] == parts[1][0]  # the cut is overlapped
    seen = [s["seg_id"] for p in parts for s in p]
    assert set(seen) == {s["seg_id"] for s in segs}  # nothing lost
    assert [s["seg_id"] for s in parts[-1]][-1] == "S040"


def test_overlap_never_stalls_on_long_lines():
    segs = _segs(5)
    parts = split_parts([500, 10, 500, 10, 10], segs, 100)  # lines longer than a whole part
    assert [len(p) for p in parts] and parts[0] == [segs[0]]
    assert {s["seg_id"] for p in parts for s in p} == {s["seg_id"] for s in segs}
    assert len(parts) <= 2 * len(segs)


def test_repeated_and_nearly_repeated_lines_are_kept_once_with_both_citations():
    items = [
        {"field": "hpi", "text": "Chest pain for two days, worse on climbing stairs.", "seg_ids": ["S002"]},
        {"field": "hpi", "text": "Chest pain for two days, worse on climbing stairs", "seg_ids": ["S004"]},  # next part
        {"field": "hpi", "text": "Chest pain for two days, worse when climbing stairs.", "seg_ids": ["S004"]},  # reworded
        {"field": "hpi", "text": "No shortness of breath.", "seg_ids": ["S006"]},
        {"field": "plan", "text": "Chest pain for two days, worse on climbing stairs.", "seg_ids": ["S002"]},  # other field
    ]
    out = _merge(items)
    hpi = [i for i in out if i["field"] == "hpi"]
    assert [i["text"] for i in hpi] == ["Chest pain for two days, worse on climbing stairs.", "No shortness of breath."]
    assert hpi[0]["seg_ids"] == ["S002", "S004"]
    assert any(i["field"] == "plan" for i in out)


def test_lines_that_differ_in_a_number_or_a_negation_are_never_merged():
    pairs = [("Paracetamol 500 mg twice a day.", "Paracetamol 250 mg twice a day."),
             ("Paracetamol 500 mg twice a day.", "Amoxicillin 500 mg twice a day."),
             ("Chest pain on exertion.", "No chest pain on exertion."),
             ("Patient has shortness of breath.", "Patient denies shortness of breath."),
             ("Fever for 3 days.", "Fever for 3 days, 102 at night.")]
    for a, b in pairs:
        items = [{"field": "hpi", "text": a, "seg_ids": ["S001"]}, {"field": "hpi", "text": b, "seg_ids": ["S002"]}]
        assert len(_merge(items)) == 2, (a, b)


def test_a_flag_suggested_by_two_overlapping_parts_is_sent_once():
    segs = _segs(4)

    class Writer:
        def __init__(self):
            self.llm = self

        def _parts(self, segments):
            return [segments[:3], segments[2:]]  # S003 is in both parts

        def create_chat_completion(self, **kw):
            return {"choices": [{"message": {"content": json.dumps(
                {"flags": [{"category": "chest_pain", "seg_ids": ["S003"]}]})}}]}

    flags, problems = suggest_flags(Writer(), segs, {"chest_pain": "Chest pain"})
    assert problems == [] and len(flags) == 1 and flags[0]["seg_ids"] == ["S003"]


def test_note_lines_may_cite_the_final_transcript():
    reply = {"hpi": [{"text": "Chest pain for two days.", "seg_ids": ["F002", "S003", "X1", "F12345"]}]}
    items = notes.clean(reply, {"F002", "S003"})
    assert items == [{"field": "hpi", "text": "Chest pain for two days.", "seg_ids": ["F002", "S003"], "known": True}]
