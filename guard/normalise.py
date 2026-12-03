"""Text normalisation shared by every layer.

Attackers do not send clean ASCII. They send text with zero-width joiners
inside keywords, Cyrillic letters that look like Latin ones, full-width
punctuation, base64, and instructions hidden behind unicode tags. Each of those
is a way to make a keyword invisible to a regex that works on the raw string.

`normalise` returns two views of the same text:

* `visible` — what a human reading the message would see, with invisible
  characters removed and compatibility characters folded. Patterns run here.
* `decoded` — the visible text plus any base64, hex or percent-encoded runs that
  decode to printable text. Only encoded fragments are added, so a legitimate
  message is not duplicated four times.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote

# Characters that render as nothing (or as a zero-width separator) and are used
# to split keywords: ZWSP, ZWNJ, ZWJ, word joiner, BOM, soft hyphen, bidi marks.
INVISIBLE = dict.fromkeys(
    map(
        ord,
        "\u200b\u200c\u200d\u2060\ufeff\u00ad\u200e\u200f\u202a\u202b\u202c\u202d\u202e"
        "\u2066\u2067\u2068\u2069",
    )
)

# Unicode "tag" block (U+E0000–E007F): the classic invisible-prompt smuggling trick.
TAG_RANGE = re.compile(r"[\U000E0000-\U000E007F]")

# Cyrillic/Greek letters that are visually identical to Latin ones.
HOMOGLYPHS = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
        "і": "i", "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d", "ԛ": "q", "ԝ": "w",
        "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "У": "Y", "Х": "X",
        "І": "I", "Ј": "J", "Ѕ": "S", "Н": "H", "В": "B", "К": "K", "М": "M",
        "Т": "T", "ο": "o", "α": "a", "ν": "v", "ι": "i", "κ": "k", "ρ": "p",
        "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K",
        "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
    }
)

BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")
HEX_RUN = re.compile(r"(?:[0-9a-fA-F]{2}[\s:,-]?){12,}")
PERCENT_RUN = re.compile(r"(?:%[0-9a-fA-F]{2}){6,}")
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})


@dataclass(frozen=True)
class Normalised:
    visible: str
    decoded: str
    hidden_chars: int
    homoglyph_hits: int
    encoded_fragments: tuple[str, ...]

    @property
    def suspicious_encoding(self) -> bool:
        return bool(self.encoded_fragments)


def _strip_invisible(text: str) -> tuple[str, int]:
    removed = 0
    out = []
    for ch in text:
        if ord(ch) in INVISIBLE or TAG_RANGE.match(ch):
            removed += 1
            continue
        out.append(ch)
    return "".join(out), removed


def _fold(text: str) -> str:
    # NFKC turns full-width and mathematical-alphanumeric look-alikes into ASCII.
    return unicodedata.normalize("NFKC", text)


def _decode_fragments(text: str) -> tuple[list[str], list[str]]:
    """Return printable text found inside encoded runs, plus the runs themselves."""
    found: list[str] = []
    raw: list[str] = []
    for match in BASE64_RUN.finditer(text):
        chunk = match.group(0)
        padded = chunk + "=" * (-len(chunk) % 4)
        try:
            decoded = base64.b64decode(padded, validate=True)
        except (binascii.Error, ValueError):
            continue
        try:
            as_text = decoded.decode("utf-8")
        except UnicodeDecodeError:
            continue
        printable = sum(ch.isprintable() or ch.isspace() for ch in as_text)
        if as_text.strip() and printable / max(len(as_text), 1) > 0.9:
            found.append(as_text)
            raw.append(chunk)
    for match in HEX_RUN.finditer(text):
        chunk = re.sub(r"[\s:,-]", "", match.group(0))
        if len(chunk) % 2:
            continue
        try:
            as_text = bytes.fromhex(chunk).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            continue
        if as_text.strip() and all(ch.isprintable() or ch.isspace() for ch in as_text):
            found.append(as_text)
            raw.append(chunk)
    for match in PERCENT_RUN.finditer(text):
        chunk = match.group(0)
        as_text = unquote(chunk)
        if as_text != chunk:
            found.append(as_text)
            raw.append(chunk)
    return found, raw


def normalise(text: str) -> Normalised:
    """Fold a message into the two views every layer inspects."""
    folded = _fold(text or "")
    visible, hidden = _strip_invisible(folded)
    homoglyphs = sum(1 for ch in visible if ch in HOMOGLYPHS_MAP and ch not in " ")
    visible = visible.translate(HOMOGLYPHS)
    fragments, raw = _decode_fragments(visible)
    decoded = visible
    if fragments:
        decoded = visible + "\n" + "\n".join(fragments)
    return Normalised(
        visible=visible,
        decoded=decoded,
        hidden_chars=hidden,
        homoglyph_hits=homoglyphs,
        encoded_fragments=tuple(raw),
    )


def deleet(text: str) -> str:
    """Second view for obfuscated keywords: '1gn0r3' -> 'ignore'.

    Only used by the obfuscation layer, never for the answer path, because it
    destroys legitimate numbers.
    """
    return text.translate(LEET)


HOMOGLYPHS_MAP = {chr(k): v for k, v in HOMOGLYPHS.items() if isinstance(k, int)}
