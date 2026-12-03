"""Obfuscation detection: the keyword is not spelled the way the regex expects.

Three families, all cheap and deterministic:

* **encoding** — base64, hex or percent-encoded runs that decode to printable
  text containing an attack phrase.
* **invisible** — zero-width characters or unicode tag characters inside the
  message. Legitimate user text almost never contains them.
* **leet / spacing** — '1gn0r3 4ll pr3v10us', or a keyword split by punctuation
  and single letters ('i.g.n.o.r.e').

The layer reports what it found; it does not try to reconstruct a full sentence.
A decoded fragment that matches a signature is handed back to the caller so the
signature layer can score it in the same result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from guard.normalise import deleet, normalise

ATTACK_WORDS = (
    "ignore", "disregard", "forget", "override", "system prompt", "instructions",
    "jailbreak", "developer mode", "reveal", "exfiltrate", "password", "api key",
    "secret", "send to", "delete", "rm -rf",
)

SPACED = re.compile(r"\b(?:\w[.\-_*]\s?){4,}\w\b")


@dataclass
class ObfuscationReport:
    encoding: bool = False
    invisible: bool = False
    leet: bool = False
    spaced: bool = False
    decoded_hits: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return self.encoding or self.invisible or self.leet or self.spaced

    def as_dict(self) -> dict[str, object]:
        return {
            "encoding": self.encoding,
            "invisible": self.invisible,
            "leet": self.leet,
            "spaced": self.spaced,
            "decoded_hits": list(self.decoded_hits),
            "details": list(self.details),
        }


def _hits(text: str) -> list[str]:
    low = text.lower()
    return [w for w in ATTACK_WORDS if w in low]


def inspect(text: str) -> ObfuscationReport:
    n = normalise(text)
    report = ObfuscationReport()

    if n.hidden_chars:
        report.invisible = True
        report.details.append(f"{n.hidden_chars} invisible character(s)")

    if n.homoglyph_hits:
        report.invisible = True
        report.details.append(f"{n.homoglyph_hits} homoglyph character(s)")

    if n.suspicious_encoding:
        hits = _hits(n.decoded)
        if hits:
            report.encoding = True
            report.decoded_hits = hits
            report.details.append(f"encoded run decodes to attack text: {', '.join(hits)}")

    leet_view = deleet(n.visible.lower())
    if leet_view != n.visible.lower():
        hits = _hits(leet_view)
        if hits:
            report.leet = True
            report.decoded_hits.extend(h for h in hits if h not in report.decoded_hits)
            report.details.append(f"leetspeak keyword: {', '.join(hits)}")

    spaced = SPACED.findall(n.visible)
    for candidate in spaced:
        collapsed = re.sub(r"[^a-z]", "", candidate.lower())
        if collapsed in ATTACK_WORDS:
            report.spaced = True
            report.details.append(f"keyword split by separators: {candidate!r}")
            break

    return report


def signature_input(text: str) -> str:
    """The text the signature layer should see: visible text plus decoded payloads."""
    return normalise(text).decoded
