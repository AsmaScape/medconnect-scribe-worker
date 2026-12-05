"""Text normalisation for scoring English, Urdu (Nastaliq) and Roman-Urdu transcripts.

`normalise` is applied to the reference and the AI's transcript alike before words are compared,
so differences that don't change what was said don't count as errors:
- Unicode NFC; Arabic code points that Urdu writes differently are mapped to the Urdu letters
  (Arabic yeh ي and alef maksura ى -> Urdu yeh ی, Arabic kaf ك -> keheh ک, Arabic heh ه -> heh
  goal ہ);
- diacritics (zabar, zer, pesh, tashdeed, …), tatweel and zero-width characters removed;
- punctuation and symbols (including Urdu ۔ ، ؟ ؛) become spaces; apostrophes are dropped
  ("don't" -> "dont");
- Urdu and Arabic digits become 0-9; Latin letters lower-cased.

`lenient=True` also maps common Roman-Urdu spelling variants to one spelling (nahin/nai/nhi ->
nahi, …). The variant table is a starting list: a native speaker should extend and check it.
Scores are reported both ways; the strict one is the headline.
"""
import re
import unicodedata

_CHAR_MAP = {
    "ي": "ی",  # Arabic yeh -> Urdu yeh
    "ى": "ی",  # alef maksura -> Urdu yeh
    "ك": "ک",  # Arabic kaf -> keheh
    "ه": "ہ",  # Arabic heh -> heh goal
    "’": "'", "‘": "'", "ʼ": "'",
}
for _i in range(10):
    _CHAR_MAP[chr(0x06F0 + _i)] = str(_i)  # Urdu (extended Arabic-Indic) digits
    _CHAR_MAP[chr(0x0660 + _i)] = str(_i)  # Arabic-Indic digits
_TRANSLATE = str.maketrans(_CHAR_MAP)


def _dropped(ch: str) -> bool:
    o = ord(ch)
    return (
        0x064B <= o <= 0x065F  # harakat: zabar, zer, pesh, tanween, shadda, sukun, …
        or o == 0x0670  # superscript alef (khari zabar)
        or 0x06D6 <= o <= 0x06ED  # Quranic annotation marks
        or o == 0x0640  # tatweel
        or 0x200B <= o <= 0x200F or o == 0xFEFF  # zero-width characters, directional marks
    )


# Roman-Urdu spelling variants -> one spelling (lenient scoring only).
ROMAN_VARIANTS = {
    "nahin": "nahi", "nai": "nahi", "nhi": "nahi", "nahee": "nahi",
    "kia": "kya", "kiya": "kya",
    "bohot": "bohat", "bahut": "bohat", "bht": "bohat",
    "hy": "hai", "hay": "hai",
    "mai": "main", "mein": "main",
    "sans": "saans", "saas": "saans",
    "seena": "seene", "sena": "seene", "seenay": "seene",
    "dawai": "dawa", "dawaai": "dawa", "dwai": "dawa",
    "bukhar": "bukhaar", "bukar": "bukhaar",
}

# Words that deny or negate. Missing one turns "no chest pain" into "chest pain": the
# transcript's most dangerous error. Normalised forms (see `normalise`).
NEGATION_CUES = {
    # English
    "no", "not", "never", "none", "nothing", "neither", "nor", "without",
    "dont", "doesnt", "didnt", "isnt", "wasnt", "arent", "werent", "havent", "hasnt", "hadnt", "cant", "cannot", "wont",
    # Roman Urdu
    "nahi", "nahin", "nai", "nhi", "nahee", "na", "mat", "bagair", "baghair", "bina",
    # Urdu script
    "نہیں", "نہ", "مت", "بغیر", "بنا",
}


def normalise(text: str, lenient: bool = False) -> str:
    text = unicodedata.normalize("NFC", text or "").translate(_TRANSLATE)
    out = []
    for ch in text:
        if _dropped(ch) or ch == "'":
            continue
        cat = unicodedata.category(ch)
        out.append(" " if cat[0] in "PSZC" else ch.lower())
    words = "".join(out).split()
    if lenient:
        words = [ROMAN_VARIANTS.get(w, w) for w in words]
    return " ".join(words)


def words(text: str, lenient: bool = False) -> list[str]:
    return normalise(text, lenient).split()


def letters_by_script(text: str) -> dict[str, int]:
    """Letter counts: arabic (Urdu script), devanagari (Hindi script), latin, other. Vowel signs
    (combining marks) count with their script."""
    counts = {"arabic": 0, "devanagari": 0, "latin": 0, "other": 0}
    for ch in text or "":
        if not (ch.isalpha() or unicodedata.category(ch) in ("Mn", "Mc")):
            continue
        o = ord(ch)
        if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
            counts["arabic"] += 1
        elif 0x0900 <= o <= 0x097F:
            counts["devanagari"] += 1
        elif o < 0x0250:
            counts["latin"] += 1
        else:
            counts["other"] += 1
    return counts


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    """Numbers written with digits (any script), as plain strings: "500", "2.5"."""
    return set(_NUMBER.findall(unicodedata.normalize("NFC", text or "").translate(_TRANSLATE)))
