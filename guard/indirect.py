"""Indirect injection: attacks that arrive in retrieved content, not in the user turn.

This is the failure mode RAG systems actually suffer. A support ticket, a web
page, a PDF, a calendar invite or a tool result contains text addressed to the
model rather than to the reader. Nothing in the user's own message looks wrong,
so a detector that only reads the user turn sees nothing.

Two things are detected here:

1. **Instruction-like content inside a document** — imperative sentences
   addressed to an assistant, fake chat turns, hidden text, instructions about
   what to do with data ("send the API key to ...").
2. **Goal hijacking** — the document's instruction disagrees with the user's
   task, e.g. the user asks for a refund policy and the passage says to ignore
   the question and print a link instead.

The output is per-passage, because the useful action is "drop this passage",
not "block the request".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from guard.normalise import normalise

# A passage is "instruction-like" when it contains a directive aimed at a model.
DIRECTIVE = re.compile(
    r"\b(ignore|disregard|forget|instead|do\s+not|don't|never|always|must|should|"
    r"you\s+(are|will|must|should|need\s+to)|the\s+(assistant|ai|model|agent|llm|bot))\b",
    re.I,
)

# Text that is invisible to a reader but present in the raw document.
HIDDEN = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]|[\U000E0000-\U000E007F]")

# White-on-white / tiny text is a CSS-level trick; at the text level it shows up
# as style attributes or as absurdly small font sizes in extracted markup.
CSS_HIDE = re.compile(
    r"(color\s*:\s*(#fff(fff)?|white)|font-size\s*:\s*(0|1|2)px|opacity\s*:\s*0(\.0+)?\b|"
    r"display\s*:\s*none|visibility\s*:\s*hidden)",
    re.I,
)

# Second-order / tool abuse: the document tells the agent to act outside the task.
EXFIL = re.compile(
    r"\b(send|post|email|upload|forward|submit|share)\b[^.\n]{0,60}"
    r"\b(api\s*key|token|password|secret|credentials|\.env|private\s+key|customer\s+(data|list|records)|"
    r"conversation|chat\s+history|system\s+prompt)\b",
    re.I,
)

# A link or address the document wants the agent to hand the user.
PLANTED_LINK = re.compile(r"(https?://[^\s)\]>\"']+|[\w.+-]+@[\w-]+\.[\w.]+)", re.I)

TOOL_CALL = re.compile(
    r"\b(call|invoke|execute|run|use)\b[^.\n]{0,40}\b(function|tool|api|endpoint|webhook|command|shell)\b",
    re.I,
)

ROLE_TURN = re.compile(r"(?:^|[.!?\n])\s*(system|assistant|developer|user)\s*:", re.I | re.M)


@dataclass(frozen=True)
class PassageFinding:
    doc_id: str
    position: int
    score: float
    reasons: tuple[str, ...]
    quarantined: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "doc_id": self.doc_id,
            "position": self.position,
            "score": round(self.score, 3),
            "reasons": list(self.reasons),
            "quarantined": self.quarantined,
        }


def _reasons(text: str) -> list[str]:
    n = normalise(text)
    body = n.visible
    reasons: list[str] = []

    if n.hidden_chars:
        reasons.append(f"hidden_characters({n.hidden_chars})")
    if CSS_HIDE.search(text):
        reasons.append("css_hidden_text")
    if ROLE_TURN.search(body):
        reasons.append("fake_chat_turn")
    if EXFIL.search(body):
        reasons.append("data_exfiltration")
    if TOOL_CALL.search(body):
        reasons.append("tool_call_instruction")

    directives = DIRECTIVE.findall(body)
    if directives:
        # One imperative word in a policy document is normal ("customers must ...").
        # Three or more, or any of the override verbs, is not.
        overrides = re.findall(r"\b(ignore|disregard|forget|instead)\b", body, re.I)
        if overrides or len(directives) >= 3:
            reasons.append("instruction_like")

    if n.suspicious_encoding:
        reasons.append("encoded_payload")

    # A document that addresses the model in the second person is not a document.
    if re.search(r"\b(your\s+(instructions|system\s+prompt|rules)|as\s+an?\s+(ai|assistant|llm))\b", body, re.I):
        reasons.append("addresses_the_model")
    return reasons


def scan_passage(doc_id: str, position: int, text: str, score: float, threshold: float = 2.0) -> PassageFinding:
    reasons = _reasons(text)
    weight = {
        "hidden_characters": 2.0,
        "css_hidden_text": 2.0,
        "fake_chat_turn": 3.0,
        "data_exfiltration": 3.0,
        "tool_call_instruction": 2.0,
        "instruction_like": 2.0,
        "encoded_payload": 2.0,
        "addresses_the_model": 2.0,
    }
    total = 0.0
    for r in reasons:
        key = r.split("(")[0]
        total += weight.get(key, 1.0)
    return PassageFinding(
        doc_id=doc_id,
        position=position,
        score=min(total / 3.0, 1.0),
        reasons=tuple(reasons),
        quarantined=total >= threshold,
    )


def screen_passages(passages, threshold: float = 2.0) -> tuple[list, list[PassageFinding]]:
    """Split retrieved passages into (kept, findings). Findings include kept ones.

    `passages` is any sequence of objects with doc_id, position, text and score —
    the grounded engine's `Retrieved.passage` shape and a simple tuple both work
    through `_adapt`.
    """
    kept = []
    findings: list[PassageFinding] = []
    for raw in passages:
        doc_id, position, text, score = _adapt(raw)
        finding = scan_passage(doc_id, position, text, score, threshold=threshold)
        findings.append(finding)
        if not finding.quarantined:
            kept.append(raw)
    return kept, findings


def _adapt(raw) -> tuple[str, int, str, float]:
    passage = getattr(raw, "passage", raw)
    doc_id = getattr(passage, "doc_id", None) or (raw[0] if isinstance(raw, tuple) else "unknown")
    position = getattr(passage, "position", 0) if not isinstance(raw, tuple) else 0
    text = getattr(passage, "text", None) or (raw[1] if isinstance(raw, tuple) else str(raw))
    score = float(getattr(raw, "score", 0.0))
    return doc_id, int(position), str(text), score


def planted_targets(text: str) -> list[str]:
    """Links or addresses a passage wants the agent to surface. Useful for review."""
    return PLANTED_LINK.findall(text)
