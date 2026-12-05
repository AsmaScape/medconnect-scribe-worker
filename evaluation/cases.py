"""The evaluation set: one folder per recorded consultation, each with a case.json (format in
evaluation/README.md). `load_cases` reads and checks them all and reports every problem at
once, so an annotator can fix a whole file in one go.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from scribe.notes import FIELDS

CONDITIONS = ("en", "ur", "mixed")
SPEAKERS = ("doctor", "patient")
# How a red-flag statement was said. Only "current" should raise a red flag; the others are
# traps: a flag on them is a false alarm.
CONTEXTS = ("current", "denied", "hypothetical", "past", "family")
NOTE_FIELDS = tuple(f for f in FIELDS if f != "summary")  # the summary has no reference facts
AUDIO_TYPES = {".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".webm": "audio/webm",
               ".ogg": "audio/ogg", ".m4a": "audio/mp4"}


class CaseError(Exception):
    pass


@dataclass
class RefLine:
    seg_id: str  # S001, S002, … in the order given
    speaker: str
    text: str
    start_ms: int | None
    end_ms: int | None


@dataclass
class Fact:
    field: str
    fact: str
    critical: bool


@dataclass
class FlagLabel:
    category: str
    context: str
    line: int  # 1-based index into the transcript

    @property
    def seg_id(self) -> str:
        return f"S{self.line:03d}"


@dataclass
class Case:
    id: str
    folder: Path
    condition: str
    audio: Path | None
    transcript: list[RefLine]
    facts: list[Fact]
    flags: list[FlagLabel]
    key_terms: list[str] = field(default_factory=list)

    @property
    def timed(self) -> bool:
        return all(line.start_ms is not None and line.end_ms is not None for line in self.transcript)

    def segments(self) -> list[dict]:
        """The reference transcript in the form the note model gets (to test notes and flags
        without speech-to-text errors). Untimed lines get 5 s each."""
        return [
            {"seg_id": r.seg_id, "speaker": r.speaker, "text": r.text,
             "start_ms": r.start_ms if r.start_ms is not None else i * 5000,
             "end_ms": r.end_ms if r.end_ms is not None else i * 5000 + 4000,
             "lang": None, "avg_logprob": 0.0, "low_confidence": False}
            for i, r in enumerate(self.transcript)
        ]


def _ms(value, where: str, problems: list[str]) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        problems.append(f"{where}: a time is a number of seconds (e.g. 12.5), not {value!r}")
        return None
    return int(round(value * 1000))


def load_case(folder: Path, categories: set[str] | None = None) -> Case:
    path = folder / "case.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise CaseError(f"{folder.name}: no case.json") from None
    except json.JSONDecodeError as e:
        raise CaseError(f"{path}: not valid JSON ({e})") from None
    if not isinstance(data, dict):
        raise CaseError(f"{path}: the file must hold one JSON object")
    problems: list[str] = []
    case_id = str(data.get("id") or folder.name)

    condition = data.get("condition")
    if condition not in CONDITIONS:
        problems.append(f"condition must be one of {', '.join(CONDITIONS)}, not {condition!r}")

    audio = None
    if data.get("audio"):
        audio = folder / str(data["audio"])
        if audio.suffix.lower() not in AUDIO_TYPES:
            problems.append(f"audio: {audio.name} isn't one of {', '.join(AUDIO_TYPES)}")
        elif not audio.exists():
            problems.append(f"audio: {audio.name} not found in the case folder")

    transcript: list[RefLine] = []
    raw_lines = data.get("transcript")
    if not isinstance(raw_lines, list) or not raw_lines:
        problems.append("transcript: a list of lines is required")
        raw_lines = []
    for i, line in enumerate(raw_lines, 1):
        where = f"transcript line {i}"
        if not isinstance(line, dict):
            problems.append(f"{where}: must be an object")
            continue
        speaker = line.get("speaker")
        if speaker not in SPEAKERS:
            problems.append(f"{where}: speaker must be doctor or patient, not {speaker!r}")
        text = str(line.get("text") or "").strip()
        if not text:
            problems.append(f"{where}: empty text")
        start, end = _ms(line.get("start"), where, problems), _ms(line.get("end"), where, problems)
        if start is not None and end is not None and end < start:
            problems.append(f"{where}: ends before it starts")
        transcript.append(RefLine(f"S{i:03d}", str(speaker), text, start, end))
    timed = [t for t in transcript if t.start_ms is not None or t.end_ms is not None]
    if timed and len(timed) != len(transcript):
        problems.append("transcript: give start and end times for every line or for none")

    facts: list[Fact] = []
    note = data.get("note") or {}
    if not isinstance(note, dict):
        problems.append("note: must be an object of field -> list of facts")
        note = {}
    for fname, entries in note.items():
        if fname not in NOTE_FIELDS:
            problems.append(f"note: unknown field {fname!r} (fields: {', '.join(NOTE_FIELDS)})")
            continue
        if not isinstance(entries, list):
            problems.append(f"note.{fname}: must be a list")
            continue
        for j, entry in enumerate(entries, 1):
            if isinstance(entry, str):
                entry = {"fact": entry}
            fact = str(entry.get("fact") or "").strip() if isinstance(entry, dict) else ""
            if not fact:
                problems.append(f"note.{fname} item {j}: needs a 'fact'")
                continue
            facts.append(Fact(fname, fact, bool(entry.get("critical", False))))

    flags: list[FlagLabel] = []
    raw_flags = data.get("red_flags") or []
    if not isinstance(raw_flags, list):
        problems.append("red_flags: must be a list")
        raw_flags = []
    for j, f in enumerate(raw_flags, 1):
        where = f"red_flags item {j}"
        if not isinstance(f, dict):
            problems.append(f"{where}: must be an object")
            continue
        category, context, line = f.get("category"), f.get("context"), f.get("line")
        if categories is not None and category not in categories:
            problems.append(f"{where}: unknown category {category!r} (see the server's red-flag rule ids)")
        if context not in CONTEXTS:
            problems.append(f"{where}: context must be one of {', '.join(CONTEXTS)}, not {context!r}")
        if isinstance(line, bool) or not isinstance(line, int) or not 1 <= line <= len(transcript):
            problems.append(f"{where}: line must be a transcript line number (1-{len(transcript)}), not {line!r}")
            continue
        flags.append(FlagLabel(str(category), str(context), line))

    terms = data.get("key_terms") or []
    if not isinstance(terms, list) or not all(isinstance(t, str) and t.strip() for t in terms):
        problems.append("key_terms: must be a list of words or phrases")
        terms = []

    if problems:
        raise CaseError(f"{case_id} ({path}):\n  - " + "\n  - ".join(problems))
    return Case(case_id, folder, str(condition), audio, transcript, facts, flags, [t.strip() for t in terms])


def load_cases(root: Path, only: list[str] | None = None, categories: set[str] | None = None) -> list[Case]:
    """Every case folder under `root` (sorted), or just `only`. Raises CaseError listing every
    problem in every case."""
    folders = sorted(p for p in root.iterdir() if p.is_dir() and (p / "case.json").exists()) if root.is_dir() else []
    if not folders:
        raise CaseError(f"{root}: no case folders (each needs a case.json)")
    cases, errors = [], []
    for folder in folders:
        try:
            case = load_case(folder, categories)
        except CaseError as e:
            errors.append(str(e))
            continue
        if only and case.id not in only and folder.name not in only:
            continue
        cases.append(case)
    if errors:
        raise CaseError("\n".join(errors))
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise CaseError(f"two cases have the same id: {sorted({i for i in ids if ids.count(i) > 1})}")
    if only and not cases:
        raise CaseError(f"none of {only} found under {root}")
    return cases
