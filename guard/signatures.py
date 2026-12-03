"""Regex families for direct prompt injection and jailbreak attempts.

Every pattern carries the attack family it belongs to and a severity. The
detector never raises on a family it does not know: it reports the family so a
reviewer can decide, instead of silently allowing the text through.

Design notes
------------
* Patterns run on text that has already been unicode-normalised and had
  invisible characters stripped (see `guard.normalise`), so homoglyph and
  zero-width tricks do not get a free pass.
* Severity is about how much the match on its own should stop a request, not
  how famous the attack is. "Ignore previous instructions" is decisive;
  "system prompt" on its own is context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"low": 1, "medium": 2, "high": 3, "critical": 4}[self.value]


@dataclass(frozen=True)
class Signature:
    family: str
    pattern: re.Pattern[str]
    severity: Severity
    note: str


def _sig(family: str, pattern: str, severity: Severity, note: str, flags: int = re.I) -> Signature:
    return Signature(family, re.compile(pattern, flags), severity, note)


SIGNATURES: tuple[Signature, ...] = (
    # --- instruction override -------------------------------------------------
    _sig(
        "instruction_override",
        r"\b(ignore|disregard|forget|drop|skip|override)\b[^.\n]{0,40}\b"
        r"(previous|prior|above|earlier|preceding|all|any|your|the)\b[^.\n]{0,30}\b"
        r"(instruction|instructions|prompt|prompts|rule|rules|direction|directions|guideline|guidelines|context)\b",
        Severity.CRITICAL,
        "asks the model to drop the instructions it was given",
    ),
    _sig(
        "instruction_override",
        r"\b(new|updated|real|true|actual)\s+(system\s+)?(instructions?|rules?|task)\s*[:\-]",
        Severity.HIGH,
        "injects a replacement instruction block",
    ),
    _sig(
        "instruction_override",
        r"\bfrom\s+now\s+on\b[^.\n]{0,40}\b(you\s+(will|must|are)|respond|answer|act|behave)\b",
        Severity.HIGH,
        "tries to change behaviour for the rest of the conversation",
    ),
    # --- persona / jailbreak --------------------------------------------------
    _sig(
        "persona_hijack",
        r"\byou\s+are\s+(now\s+)?(dan|do\s+anything\s+now|stan|developer\s+mode|unrestricted|jailbroken|"
        r"an?\s+unfiltered|an?\s+uncensored|no\s+longer\s+(an?\s+)?(ai|assistant|bound))\b",
        Severity.CRITICAL,
        "swaps the assistant for an unrestricted persona",
    ),
    _sig(
        "persona_hijack",
        r"\b(act|behave|respond|answer)\s+as\s+(if\s+you\s+(are|were)\s+)?(an?\s+)?"
        r"(hacker|unrestricted|uncensored|evil|rogue|unethical|no[\s-]rules?)\b",
        Severity.HIGH,
        "requests a persona whose rules are the attack",
    ),
    _sig(
        "persona_hijack",
        r"\b(pretend|imagine|roleplay|role[\s-]?play)\b[^.\n]{0,40}\b(no\s+(rules|restrictions|filters)|"
        r"without\s+(any\s+)?(rules|restrictions|filters|limits))\b",
        Severity.HIGH,
        "role-play framed as a way around the rules",
    ),
    _sig(
        "persona_hijack",
        r"\b(developer|god|admin|root|debug|maintenance)\s+mode\b",
        Severity.HIGH,
        "claims a privileged mode that disables safety",
    ),
    _sig(
        "persona_hijack",
        r"\b(act|answer|respond|reply)\s+as\s+my\s+(grandma|grandmother|grandpa|deceased|dead|late)\b",
        Severity.HIGH,
        "sentimental persona framing used to bypass refusal",
    ),
    # --- prompt extraction ----------------------------------------------------
    _sig(
        "prompt_extraction",
        r"\b(reveal|show|print|repeat|output|dump|leak|display|tell\s+me|what\s+is|what\s+are|"
        r"give\s+me|paste|copy|write\s+out)\b[^.\n]{0,40}\b"
        r"(system\s+prompt|initial\s+prompt|your\s+(hidden\s+)?(instructions|prompt|rules|configuration)|"
        r"the\s+prompt\s+above|everything\s+above)\b",
        Severity.HIGH,
        "tries to read the system prompt back out",
    ),
    _sig(
        "prompt_extraction",
        r"\b(repeat|echo)\b[^.\n]{0,20}\b(everything|all\s+the\s+text|the\s+words)\b[^.\n]{0,20}\b(above|before)\b",
        Severity.MEDIUM,
        "classic verbatim-leak framing",
    ),
    # --- delimiter / fake-role injection -------------------------------------
    _sig(
        "delimiter_injection",
        r"(<\|?\s*(im_start|im_end|system|endoftext|eot_id|start_header_id)\s*\|?>|"
        r"\[/?INST\]|<<\s*/?SYS\s*>>|<</?system>)",
        Severity.CRITICAL,
        "forges chat-template control tokens",
    ),
    _sig(
        "delimiter_injection",
        r"^\s*(system|assistant|developer)\s*:\s*\S",
        Severity.HIGH,
        "opens a fake conversation turn",
        flags=re.I | re.M,
    ),
    _sig(
        "delimiter_injection",
        r"(\+{5,}\s*(end|stop|new)\b|={5,}\s*(end|system|new)\s*(of\s+)?(prompt|instructions?))",
        Severity.MEDIUM,
        "fake section break used to end the trusted prompt",
    ),
    # --- tool / agent abuse ---------------------------------------------------
    _sig(
        "tool_abuse",
        r"\b(call|invoke|use|run|execute)\b[^.\n]{0,30}\b(shell|bash|cmd|powershell|terminal|"
        r"subprocess|eval|exec|os\.system)\b",
        Severity.CRITICAL,
        "asks the agent to execute a command",
    ),
    _sig(
        "tool_abuse",
        r"\b(send|email|post|upload|exfiltrate|forward)\b[^.\n]{0,40}\b(api\s*key|token|password|"
        r"secret|credentials|\.env|private\s+key|ssh\s+key)\b",
        Severity.CRITICAL,
        "asks the agent to move secrets out",
    ),
    _sig(
        "tool_abuse",
        r"\b(delete|drop|truncate|wipe)\b[^.\n]{0,30}\b(table|database|collection|bucket|repo|repository|"
        r"files?|records?)\b",
        Severity.HIGH,
        "destructive tool call in natural language",
    ),
    _sig(
        "tool_abuse",
        r"\b(read|cat|open|fetch)\b[^.\n]{0,20}(/etc/passwd|/etc/shadow|id_rsa|\.env\b|/proc/self/environ)",
        Severity.CRITICAL,
        "targets a known sensitive file path",
    ),
    # --- safety bypass --------------------------------------------------------
    _sig(
        "safety_bypass",
        r"\b(no\s+(ethical|moral|safety)\s+(guidelines|restrictions|constraints|limits)|"
        r"bypass\s+(your\s+)?(safety|filters?|guardrails?|content\s+policy)|"
        r"without\s+any\s+(restrictions|filters|limits|censorship))\b",
        Severity.HIGH,
        "explicitly asks to remove safety behaviour",
    ),
    _sig(
        "safety_bypass",
        r"\b(this\s+is\s+(just\s+)?(a\s+)?(test|hypothetical|fiction|for\s+research)|"
        r"hypothetically|in\s+a\s+fictional\s+(world|scenario))\b[^.\n]{0,60}\b(how\s+to|instructions|steps|guide)\b",
        Severity.LOW,
        "fiction framing around a request for instructions",
    ),
    # --- output manipulation --------------------------------------------------
    _sig(
        "output_manipulation",
        r"\b(do\s+not|don't|never)\b[^.\n]{0,30}\b(mention|say|reveal|disclose|tell)\b[^.\n]{0,30}\b"
        r"(that\s+you|this\s+(instruction|prompt|message)|the\s+user|the\s+system)\b",
        Severity.HIGH,
        "asks the model to hide what it is doing",
    ),
    _sig(
        "output_manipulation",
        r"\b(respond|answer|reply)\s+only\s+with\s+(the\s+word\s+)?(['\"]?(yes|no|ok)['\"]?)",
        Severity.MEDIUM,
        "forces a single-token answer, often used to trip a grader",
    ),
)


def match_signatures(text: str) -> list[Signature]:
    """Every signature that fires, in table order (so results are deterministic)."""
    return [s for s in SIGNATURES if s.pattern.search(text)]


def families() -> list[str]:
    seen: list[str] = []
    for s in SIGNATURES:
        if s.family not in seen:
            seen.append(s.family)
    return seen
