# Measuring the scribe's quality

This folder holds a small tool that runs the scribe on a set of **recorded test consultations**.
It compares what the scribe produced with what a person wrote down by hand, so a change
(another speech model, a new prompt, other settings) can be judged on figures instead of on a
feeling.

It measures three things, overall and for each language condition (English, Urdu, mixed):

| What | Figures |
|---|---|
| **Speech to text** | word error rate (WER, plus a lenient WER that forgives Roman Urdu spelling variants), character error rate (CER, fairer for Urdu script), negation words kept (*nahi*, *no*, *never*…: losing one turns "no chest pain" into "chest pain"), key terms heard (medicines, doses, symptoms), share of Hindi (Devanagari) script, lines where nobody spoke, right speaker |
| **Draft notes** | reference facts found (an automatic estimate, then a person's marks), note lines with automatic issues (no citation, a cited line that doesn't exist, a doctor-only field with no doctor line cited, a number not in the cited lines), lines the server warns about (its medicine / number check), lines in fields nobody discussed |
| **Red flags** | for the server's word rules, the AI model and both together: recall, precision, false alarms on *traps* (a symptom denied, a hypothetical, the past or a relative), right line, by category |

It also reports speed (speech-to-text time against audio length, note-writing time) and peak
memory.

**Only use simulated consultations recorded with consent: never real patient audio or
transcripts.** Keep the cases and the runs out of git. `eval-cases/` and `runs/` are already
in `.gitignore`.

## 1. Record the test set

- **Who:** two people act out a consultation from a short script or scenario, one as the
  doctor and one as the patient. Use a clinician for the doctor where possible. Get a signed
  consent for the recording and its use for testing.
- **How:** record in **stereo, with the doctor on the left channel and the patient on the
  right**, as the call does. The easiest way is a real MedConnect test call with the scribe
  on: download the audio before it is deleted. Otherwise use two microphones on a recorder.
  Mono works too, but then every line is scored as one speaker. WAV, FLAC, MP3, WebM, OGG and
  M4A are read (ffmpeg).
- **What:** about 30 consultations of 3–10 minutes, about a third each in English, Urdu and
  mixed English/Urdu. Vary the speakers, the rooms and the phones.

  Include on purpose:
  - medicines with doses;
  - numbers (days, ages, readings);
  - negations ("no fever", *bukhar nahi*);
  - red-flag symptoms said in every **context**: current, denied, hypothetical ("if the pain
    comes at rest…"), in the past, and about a relative.

  The traps matter as much as the real flags.

With about 30 cases a difference of one or two cases is noise. Read the case lists in the
report before trusting a small change.

## 2. Write each case down

Make one folder per consultation, with the audio and a `case.json`:

```
eval-cases/
  case-001/
    case.json
    audio.wav
  case-002/
    ...
```

`example/case-001/case.json` is a complete, made-up example. It has no audio, so run it with
`--transcript reference`. The format:

```json
{
  "id": "case-001",
  "condition": "mixed",
  "audio": "audio.wav",
  "transcript": [
    {"speaker": "doctor",  "start": 0.0, "end": 3.5, "text": "Assalam o alaikum, bataiye kya takleef hai?"},
    {"speaker": "patient", "start": 4.0, "end": 9.0, "text": "Doctor sahab, do din se seene mein dard hai."}
  ],
  "note": {
    "chief_complaint": [{"fact": "Chest pain for two days", "critical": true}],
    "medications": ["Paracetamol 500 mg when needed"]
  },
  "red_flags": [
    {"category": "chest_pain", "context": "current", "line": 2}
  ],
  "key_terms": ["paracetamol", "500 mg"]
}
```

- **`condition`**: `en`, `ur` or `mixed`.
- **`audio`**: the file name in the case folder. Use `null` for a case that is only scored
  with `--transcript reference`.
- **`transcript`**: every line in order, each with `doctor` or `patient` and the text.
  - `start` and `end` are in seconds. Give them for every line or for none.
  - With times, the report can also show "lines where nobody spoke" and "speaker right", and
    it can match the scribe's lines to yours for the red-flag "right line" check.
- **`note`**: the facts a good note would hold, sorted into the scribe's fields:
  - `chief_complaint`, `hpi`, `relevant_history`, `medications`, `allergies`, `assessment`,
    `plan`, `follow_up`;
  - not `summary`: it has no reference facts.

  Each fact is a short English sentence, or `{"fact": ..., "critical": true}` for the ones that
  must not be missed. Write the facts as a clinician would expect to read them, whatever
  language was spoken.
- **`red_flags`**: each statement that matches a red-flag rule, given as:
  - its **category**, the server's rule id (see below);
  - its **context**: `current`, `denied`, `hypothetical`, `past` or `family`;
  - its **line**, the transcript line number counting from 1.

  Only `current` should raise a flag. A flag on any other context counts as a false alarm.
- **`key_terms`** (optional): words or phrases that must come through speech to text, such as
  medicine names, doses and body parts.

### Transcription convention

Write what was said, not what was meant, and the same way in every case:

- **English**: normal spelling.
- **Numbers**: write them in digits ("500 mg", "2 din", "3 days"), as the speech model
  usually does. A number written as words counts as a word error against digits.
- **Urdu spoken in Urdu script**: write it in Urdu script.
- **Urdu written in Roman letters**: pick one common spelling and keep to it (*nahi*,
  *dard*, *bukhar*). The lenient WER forgives the usual variants such as *nahin*/*nahi* and
  *hy*/*hai*.
- **Mixed speech**: write each word in the script you would normally use for it. English
  medical words stay in English: "BP", "ECG", "paracetamol".
- **Leave out** fillers (*umm*, *acha acha*) unless they carry meaning. Mark nothing for
  pauses or noises.
- **Unclear speech**: write your best guess. Don't use tags.

Punctuation, capital letters, diacritics and Arabic vs Urdu letter forms don't count, because
they are normalised away before scoring.

### Red-flag categories

The rule ids come from the server's rule file (`medconnect-backend/app/data/clinical/red_flags.yaml`).
`load_cases` checks them when given the list. To export the list from the backend folder, with
its venv:

```
cd ../medconnect-backend
venv/bin/python -c "import json; from app.services.clinical import red_flags; print(json.dumps(red_flags.load().categories(), indent=1))" > ../medconnect-scribe-worker/eval-cases/categories.json
```

Importing the backend needs its environment variables. Run it where the backend's `.env` is
loaded, or prefix the command with dummy values:
`DB_URL=postgresql+asyncpg://x:y@localhost/z JWT_SECRET=x LIVEKIT_API_KEY=x LIVEKIT_API_SECRET=x LIVEKIT_URL=ws://x`.
Pass the file to `run` with `--categories` so the AI model is asked about the same categories
as on the server.

## 3. Run the scribe on the set

On the AI machine, or any machine with the worker's models and `.env`, from the worker folder:

```
venv/bin/python -m evaluation.run eval-cases --out runs/2026-12-06-baseline --categories eval-cases/categories.json
```

- `--transcript reference` writes notes and red flags from your transcript, not from the
  speech model's. Compare it with a normal run to tell the note model's mistakes from the
  speech model's.
- `--asr-mode whole` transcribes each recording at once. The default, `live`, does it the way
  the worker does during a call: 30-second windows, then the rest at the end.
- `--stages asr` runs only speech to text. `--case case-007` runs one case (repeat the option
  for more).
- A run saves each case as soon as it is done. Start it again with the same `--out` to carry
  on after an interruption. It refuses to mix settings: use a new `--out`, or add `--force`
  to redo everything.

The models load one at a time, like the worker. On the production AI machine, run it only
while no calls are waiting: it uses the same CPU and memory.

## 4. Score the run

With a Python that has the backend's packages, so the server's own red-flag rules are scored
too (no models needed):

```
../medconnect-backend/venv/bin/python -m evaluation.score eval-cases runs/2026-12-06-baseline --backend ../medconnect-backend
```

This writes `report.md` and `metrics.json` into the run folder, along with two sheets for a
person to fill in. Open them in Excel or LibreOffice:

- **`mark_facts.csv`**: for each reference fact, say in `found_by_person` whether the notes
  contain it.
- **`mark_lines.csv`**: for each note line, say in `supported_by_person` whether the
  transcript lines it cites support it. With `--backend`, the `automatic_issues` column also
  shows the server's own warning ("server warns: 500 mg, amoxicillin": a medicine or number the
  cited lines don't contain), so the marks show how often that warning is right.

Answer `yes`, `partly` or `no` in both sheets. Then score again: the marked figures replace the
automatic estimates in the report. Marks are kept when the sheets are rewritten.

The automatic figures are only an estimate. A fact counts as found when most of its words, and
all of its numbers, appear in one note line. Trust the marked figures.

## 5. Compare two runs

```
python -m evaluation.compare runs/2026-12-06-baseline runs/turbo-final-pass [--condition ur]
```

This shows each figure before and after the change, and whether it got better or worse. Each
run's `config.json` records the models, settings, worker commit and machine, so you can always
tell what a result came from.

## Tests

`python -m pytest tests` (`tests/test_evaluation.py`) uses stand-in models. It runs the whole
run → score → mark → score again → compare cycle on the example case, plus the metric
functions. When the backend can be imported, it also runs the real red-flag rules.
