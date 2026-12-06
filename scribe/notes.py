"""Draft notes and a short summary from the transcript, with a small local model (llama.cpp).

The model writes English notes whatever language was spoken, and every line must cite the
transcript lines (S001, …, or F001, … in the final transcript) it comes from. Its reply is held to valid JSON while it's generated
(llama.cpp's JSON grammar) and its shape is checked here; the server checks again (unsupported
lines are marked, assessment/plan/follow-up must cite the doctor). The shape is shown to the
model as an example rather than enforced token by token: held to the full schema, small models
take the cheapest path and return every list empty. It never sees anything but
the transcript, and it runs on this machine: nothing goes to an outside AI service.

A transcript too long for the model's context is split into parts that overlap by a few lines
(a fact said across a cut is then wholly inside one part); their notes are joined, and a line
repeated by two parts (the same words, or nearly) is kept once.
"""
import difflib
import gc
import json
import logging
import os
import re

logger = logging.getLogger(__name__)

FIELDS = ("summary", "chief_complaint", "hpi", "relevant_history", "medications", "allergies",
          "assessment", "plan", "follow_up")
# Tokens the model sees at once: instructions + transcript + reply. Bigger needs more memory
# (a 4B model at 8192 peaked at 3.5 GB on the 3.7 GB machine); a longer transcript is split.
DEFAULT_CONTEXT = 4096
REPLY_TOKENS = 1500
# Each part after the first starts with the end of the one before: about this share of a part.
OVERLAP_SHARE = 0.15
# Two lines of one field this alike (difflib ratio, ignoring case) are the same line.
SAME_LINE = 0.85
SUMMARY_MAX = 4
ITEMS_MAX_PER_FIELD = 12
_SEG = re.compile(r"^[SF]\d{3,4}$")  # a live (S001) or final (F001) transcript line
# Lines that only say nothing was found ("None", "N/A", "Not mentioned"): dropped.
_EMPTY = re.compile(r"^(none|nil|n/?a|not (mentioned|discussed|stated|reported)|no(ne)? (known|reported))\.?$", re.I)

_ITEM = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "seg_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["text", "seg_ids"],
    "additionalProperties": False,
}
# The reply's shape (documentation, and what clean() accepts); see the module docstring.
SCHEMA = {
    "type": "object",
    "properties": {f: {"type": "array", "items": _ITEM} for f in FIELDS},
    "required": list(FIELDS),
    "additionalProperties": False,
}

SYSTEM = """You are a careful medical scribe. You get the transcript of a consultation between a doctor and a patient in Pakistan. Lines may be in English, Urdu or Roman Urdu. Write draft notes in English for the doctor to check.

Rules:
- Write only what was said in the transcript. Never add a diagnosis, advice, test or medicine that nobody said.
- Every item cites the transcript line ids (for example "S004") that support it.
- assessment, plan and follow_up hold only what the Doctor said. If the doctor didn't say it, leave the list empty.
- If something wasn't discussed, leave its list empty.
- One short sentence per item. Put each fact in its own field: an illness of a family member goes in relevant_history, never in medications.
- Never write "None", "not mentioned" or similar: leave the list empty instead.

Fields:
- summary: 2 to 4 short sentences about the visit.
- chief_complaint: why the patient came.
- hpi: the story of the current problem (when it started, how it feels, what makes it better or worse).
- relevant_history: past illnesses, operations, family and social history that were mentioned.
- medications: medicines the patient takes or was told to take, with dose if said.
- allergies: allergies mentioned.
- assessment: the doctor's stated impression.
- plan: tests, treatment and advice the doctor gave.
- follow_up: when to come back, as the doctor said.

Reply with one JSON object and nothing else. It has exactly these keys, each a list of {"text": ..., "seg_ids": [...]}; a list is empty only when that wasn't discussed. The shape (the angle brackets stand for your own words from THIS transcript):
{"summary": [{"text": "<sentence>", "seg_ids": ["<id>", "<id>"]}], "chief_complaint": [{"text": "<sentence>", "seg_ids": ["<id>"]}], "hpi": [...], "relevant_history": [...], "medications": [...], "allergies": [...], "assessment": [...], "plan": [...], "follow_up": [...]}"""


def context_size() -> int:
    """NOTE_CONTEXT, read when the model is loaded: the worker reads its .env after importing
    this module, so a value read at import would ignore it."""
    return int(os.environ.get("NOTE_CONTEXT", str(DEFAULT_CONTEXT)))


def _transcript(segments: list[dict]) -> str:
    who = {"doctor": "Doctor", "patient": "Patient"}
    return "\n".join(f"[{s['seg_id']}] {who.get(s['speaker'], 'Speaker')}: {s['text']}" for s in segments)


class NoteWriter:
    def __init__(self, model_path: str, threads: int, context: int | None = None):
        from llama_cpp import Llama

        self.context = context or context_size()
        self.llm = Llama(model_path=model_path, n_ctx=self.context, n_threads=threads, n_batch=256, verbose=False)

    def close(self) -> None:
        del self.llm
        gc.collect()

    def _tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))

    def _parts(self, segments: list[dict]) -> list[list[dict]]:
        """Split the transcript so each part (with the instructions and the reply) fits."""
        budget = self.context - REPLY_TOKENS - self._tokens(SYSTEM) - 200
        return split_parts([self._tokens(_transcript([seg])) + 1 for seg in segments], segments, budget)

    def _write(self, segments: list[dict]) -> dict:
        reply = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Transcript:\n" + _transcript(segments)},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=REPLY_TOKENS,
            repeat_penalty=1.1,
        )
        return json.loads(reply["choices"][0]["message"]["content"])

    def write(self, segments: list[dict]) -> tuple[list[dict], list[str]]:
        """(items for the server, problems worth logging). Never raises for a bad reply:
        a part the model got wrong gives no items (and a problem), the rest still count."""
        if not segments:
            return [], []
        items: list[dict] = []
        problems: list[str] = []
        for n, part in enumerate(self._parts(segments)):
            known = {s["seg_id"] for s in part}
            try:
                data = self._write(part)
            except Exception as e:  # invalid JSON, context overflow, …
                problems.append(f"part {n + 1}: {type(e).__name__}")
                continue
            items += clean(data, known)
        return _merge(items), problems


def split_parts(costs: list[int], segments: list[dict], budget: int) -> list[list[dict]]:
    """Parts of at most `budget` tokens (a line longer than that is a part of its own). Each
    part after the first starts again at the last lines of the one before, up to OVERLAP_SHARE
    of the budget, so what was said across a cut is wholly inside one part."""
    overlap = int(budget * OVERLAP_SHARE)
    parts: list[list[dict]] = []
    start = 0
    while start < len(segments):
        end, used = start, 0
        while end < len(segments) and (end == start or used + costs[end] <= budget):
            used += costs[end]
            end += 1
        parts.append(segments[start:end])
        if end >= len(segments):
            break
        # Step back over the last lines of this part, but always move forward.
        back, carried = end, 0
        while back - 1 > start and carried + costs[back - 1] <= overlap:
            back -= 1
            carried += costs[back]
        start = back
    return parts


def clean(data: dict, known: set[str]) -> list[dict]:
    """The model's reply as note items: known fields, real text, only line ids that exist."""
    out = []
    if not isinstance(data, dict):
        return out
    for field in FIELDS:
        entries = data.get(field)
        if not isinstance(entries, list):
            continue
        for entry in entries[:ITEMS_MAX_PER_FIELD]:
            if not isinstance(entry, dict):
                continue
            text = " ".join(str(entry.get("text", "")).split())[:1000]
            ids = entry.get("seg_ids") if isinstance(entry.get("seg_ids"), list) else []
            ids = [i for i in dict.fromkeys(str(x).strip() for x in ids) if _SEG.match(i)][:20]
            if text and not _EMPTY.match(text):
                # Ids that don't exist are passed on: the server marks the line unsupported.
                out.append({"field": field, "text": text, "seg_ids": ids, "known": all(i in known for i in ids)})
    return out


_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_NEGATION = re.compile(r"\b(no|not|never|denies|denied|without|none|nothing)\b|n't\b")


def _same(a: str, b: str) -> bool:
    """The same line in other words. Never when the numbers or a negation differ: "500 mg" and
    "250 mg", or "chest pain" and "no chest pain", are nearly the same text but not the same fact."""
    a, b = a.lower(), b.lower()
    if a == b:
        return True
    if sorted(_NUMBER.findall(a)) != sorted(_NUMBER.findall(b)):
        return False
    if sorted(m.group(0) for m in _NEGATION.finditer(a)) != sorted(m.group(0) for m in _NEGATION.finditer(b)):
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= SAME_LINE


def _merge(items: list[dict]) -> list[dict]:
    """One list in field order, without repeated lines: overlapping parts can say the same
    thing, in the same or nearly the same words. A repeat's cited lines join the first one's."""
    by_field: dict[str, list[dict]] = {f: [] for f in FIELDS}
    for item in items:
        kept = by_field[item["field"]]
        twin = next((k for k in kept if _same(k["text"], item["text"])), None)
        if twin is not None:
            twin["seg_ids"] = sorted(set(twin["seg_ids"]) | set(item["seg_ids"]))
            continue
        kept.append({"field": item["field"], "text": item["text"], "seg_ids": list(item["seg_ids"])})
    by_field["summary"] = by_field["summary"][:SUMMARY_MAX]
    return [i for f in FIELDS for i in by_field[f]]


FLAG_SYSTEM = """You check the transcript of a doctor-patient consultation in Pakistan (English, Urdu or Roman Urdu) for statements that may need urgent attention. Categories:
{categories}

Flag a line only when the patient says it is happening to them (or their child) now or recently, or clearly says yes to the doctor's question about it. Do not flag what is denied, only hypothetical ("if ..."), the doctor's general advice, or past habits. Cite the line ids: the patient's line, and the doctor's question too if the patient was answering it.
Reply with JSON only: {{"flags": [{{"category": "<category id>", "seg_ids": ["<id>"]}}]}} (an empty list if none)."""


def suggest_flags(writer: "NoteWriter", segments: list[dict], categories: dict[str, str]) -> tuple[list[dict], list[str]]:
    """Red-flag candidates from the note model (it catches phrasings a word list misses: in our
    test 29 of 30 new phrasings, against 3 of 30 for the rules). Each must cite a line the
    patient said; the server quotes that line. Returns (flags, problems)."""
    if not segments:
        return [], []
    system = FLAG_SYSTEM.format(categories="\n".join(f"- {k}: {v}" for k, v in categories.items()))
    speaker = {s["seg_id"]: s["speaker"] for s in segments}
    flags: list[dict] = []
    problems: list[str] = []
    for n, part in enumerate(writer._parts(segments)):
        try:
            reply = writer.llm.create_chat_completion(
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": "Transcript:\n" + _transcript(part)}],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=600,
            )
            data = json.loads(reply["choices"][0]["message"]["content"])
        except Exception as e:  # noqa: BLE001
            problems.append(f"flags part {n + 1}: {type(e).__name__}")
            continue
        for f in data.get("flags", []) if isinstance(data, dict) else []:
            if not isinstance(f, dict) or f.get("category") not in categories:
                continue
            ids = [i for i in dict.fromkeys(str(x) for x in f.get("seg_ids") or []) if i in speaker][:5]
            if any(speaker[i] in ("patient", "unknown") for i in ids) and not any(
                    g["rule_id"] == f["category"] and g["seg_ids"] == ids for g in flags):  # (overlapping parts)
                flags.append({"rule_id": f["category"], "category": categories[f["category"]], "seg_ids": ids, "labels": []})
    return flags, problems
