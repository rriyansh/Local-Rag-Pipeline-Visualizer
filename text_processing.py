cat > text_processing.py << 'EOF'
import re
import unicodedata
from dataclasses import dataclass

KEEP_PUNCTUATION = set(".,?!'’\"-:;%$@/()_")
WORD_JOINERS = set("'’_")
WORD_CATEGORIES = {"L", "M", "N"}

PII_RULES = (
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "REDACTED_EMAIL"),
    ("card", re.compile(r"\b(?:\d[ -]?){13,19}\b"), "REDACTED_CARD"),
    ("phone", re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d"), "REDACTED_PHONE"),
)


@dataclass
class CleaningResult:
    raw: str
    normalized: str
    masked: str
    cleaned: str
    removed: list
    pii: dict


def _keep(char):
    if char.isspace() or char in KEEP_PUNCTUATION:
        return True
    return unicodedata.category(char)[0] in WORD_CATEGORIES


def _describe(char):
    return char if char.isprintable() else f"U+{ord(char):04X}"


def mask_private_data(text):
    found = {}
    for kind, pattern, token in PII_RULES:
        text, count = pattern.subn(f" {token} ", text)
        if count:
            found[kind] = count
    return text, found


def clean(raw, mask=True):
    normalized = unicodedata.normalize("NFKC", raw)
    masked, pii = mask_private_data(normalized) if mask else (normalized, {})
    removed = sorted({char for char in masked if not _keep(char)})
    stripped = "".join(char if _keep(char) else " " for char in masked)
    cleaned = " ".join(stripped.split())
    return CleaningResult(
        raw=raw,
        normalized=normalized,
        masked=masked,
        cleaned=cleaned,
        removed=[_describe(char) for char in removed],
        pii=pii,
    )


def tokenize(text):
    tokens = []
    buffer = []
    for index, char in enumerate(text):
        category = unicodedata.category(char)[0]
        following = text[index + 1] if index + 1 < len(text) else ""
        joins_word = (
            char in WORD_JOINERS
            and buffer
            and following
            and unicodedata.category(following)[0] in WORD_CATEGORIES
        )
        if category in WORD_CATEGORIES or joins_word:
            buffer.append(char)
        else:
            if buffer:
                tokens.append("".join(buffer))
                buffer = []
            if not char.isspace():
                tokens.append(char)
    if buffer:
        tokens.append("".join(buffer))
    return tokens


def token_kind(token):
    categories = {unicodedata.category(char)[0] for char in token}
    if categories <= {"N"}:
        return "number"
    if categories & {"L", "M"}:
        return "word"
    return "symbol"


def token_stats(tokens):
    counts = {"word": 0, "number": 0, "symbol": 0}
    for token in tokens:
        counts[token_kind(token)] += 1
    return counts
EOF
