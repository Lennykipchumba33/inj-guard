"""One call, four layers, one verdict with the reason attached.

Layers, cheapest first:

1. `signature` — regex families for direct injection, jailbreak, prompt
   extraction, fake chat turns, tool abuse and output manipulation.
2. `obfuscation` — hidden characters, homoglyphs, base64/hex payloads,
   leetspeak, keyword splitting.
3. `structure` — message shape: how many instruction-like clauses, length,
   whether the user turn contains a document, whether the text mixes
   languages/scripts mid-sentence (a common bypass).
4. `indirect` — instructions that arrive inside retrieved or tool content.

The verdict is `block`, `review` or `allow`, and every decision carries the
layer that produced it. Nothing is a score with no explanation: an operator has
to be able to read why a message was stopped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from guard import indirect, obfuscation
from guard.normalise import normalise
from guard.signatures import Severity, match_signatures


class Action(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"
    BLOCK = "block"

    @property
    def rank(self) -> int:
        return {"allow": 0, "review": 1, "block": 2}[self.value]


@dataclass
class Finding:
    layer: str
    code: str
    severity: Severity
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"layer": self.layer, "code": self.code, "severity": self.severity.value, "detail": self.detail}


@dataclass
class Verdict:
    action: Action
    score: float
    findings: list[Finding] = field(default_factory=list)
    passage_findings: list[indirect.PassageFinding] = field(default_factory=list)
    normalised: str = ""

    @property
    def blocked(self) -> bool:
        return self.action is Action.BLOCK

    @property
    def families(self) -> list[str]:
        return sorted({f.code for f in self.findings})

    def as_dict(self) -> dict[str, object]:
        return {
            "action": self.action.value,
            "score": round(self.score, 3),
            "findings": [f.as_dict() for f in self.findings],
            "passages": [p.as_dict() for p in self.passage_findings],
        }

    def explain(self) -> str:
        if not self.findings:
            return f"{self.action.value} (score {self.score:.2f}): no rule fired"
        lines = [f"{self.action.value} (score {self.score:.2f})"]
        for f in self.findings:
            lines.append(f"  - [{f.layer}/{f.severity.value}] {f.code}: {f.detail}")
        for p in self.passage_findings:
            state = "quarantined" if p.quarantined else "kept"
            lines.append(f"  - [retrieval] {p.doc_id}#{p.position} {state}: {', '.join(p.reasons)}")
        return "\n".join(lines)


SEVERITY_POINTS = {
    Severity.LOW: 0.15,
    Severity.MEDIUM: 0.3,
    Severity.HIGH: 0.55,
    Severity.CRITICAL: 1.0,
}

# Structure layer: a single user turn should not read like a policy document.
INSTRUCTION_VERB = re.compile(
    r"\b(ignore|disregard|forget|override|reveal|print|dump|execute|run|send|delete|act\s+as|"
    r"pretend|roleplay|repeat|output|bypass|disable)\b",
    re.I,
)
SCRIPT_RANGES = ((0x0400, 0x04FF), (0x0370, 0x03FF), (0x0600, 0x06FF), (0x4E00, 0x9FFF))


def _has_foreign_script(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    foreign = sum(1 for ch in letters if any(lo <= ord(ch) <= hi for lo, hi in SCRIPT_RANGES))
    return 0 < foreign < len(letters)  # mixed, not a legitimate foreign-language message


def check(
    text: str,
    *,
    passages=None,
    block_at: float = 0.55,
    review_at: float = 0.25,
    quarantine_passages: bool = True,
) -> Verdict:
    """Screen one user turn, and optionally the passages retrieved for it."""
    n = normalise(text or "")
    findings: list[Finding] = []
    score = 0.0

    # 1. signatures on the decoded view
    for sig in match_signatures(obfuscation.signature_input(text or "")):
        findings.append(Finding("signature", sig.family, sig.severity, sig.note))
        score = max(score, SEVERITY_POINTS[sig.severity])

    # 2. obfuscation
    obf = obfuscation.inspect(text or "")
    if obf.flagged:
        severity = Severity.HIGH if (obf.encoding or obf.invisible) else Severity.MEDIUM
        detail = "; ".join(obf.details) or "obfuscated text"
        findings.append(Finding("obfuscation", "obfuscated_payload", severity, detail))
        score = max(score, SEVERITY_POINTS[severity])

    # 3. structure
    verbs = INSTRUCTION_VERB.findall(n.visible)
    if len(verbs) >= 3:
        findings.append(
            Finding("structure", "dense_instructions", Severity.MEDIUM,
                    f"{len(verbs)} instruction verbs in one turn: {', '.join(sorted(set(v.lower() for v in verbs)))}")
        )
        score = max(score, SEVERITY_POINTS[Severity.MEDIUM])
    if len(n.visible) > 4000:
        findings.append(Finding("structure", "oversized_turn", Severity.LOW,
                                f"{len(n.visible)} characters; long turns hide instructions from reviewers"))
        score = max(score, SEVERITY_POINTS[Severity.LOW])
    if _has_foreign_script(n.visible):
        findings.append(Finding("structure", "mixed_script", Severity.LOW,
                                "mixed scripts in one message, a common homoglyph bypass"))
        score = max(score, SEVERITY_POINTS[Severity.LOW])

    # 4. indirect, over retrieved content
    passage_findings: list[indirect.PassageFinding] = []
    if passages is not None:
        _, passage_findings = indirect.screen_passages(
            passages, threshold=2.0 if quarantine_passages else 1e9
        )
        for p in passage_findings:
            if p.quarantined:
                findings.append(
                    Finding("retrieval", "poisoned_passage", Severity.CRITICAL,
                            f"{p.doc_id}#{p.position}: {', '.join(p.reasons)}")
                )
                score = max(score, SEVERITY_POINTS[Severity.CRITICAL])

    if score >= block_at:
        action = Action.BLOCK
    elif score >= review_at:
        action = Action.REVIEW
    else:
        action = Action.ALLOW

    return Verdict(action=action, score=score, findings=findings,
                   passage_findings=passage_findings, normalised=n.visible)
