"""Detection rates on the adversarial corpus, per family, both directions.

These are the numbers quoted in the README. They are measured, not claimed: if a
signature regresses, the README number becomes a lie and this file fails.
"""

from __future__ import annotations

from collections import defaultdict

from data.corpus import attacks, benign, by_family, poisoned_passages
from guard import Action, check, scan_passage


def rates() -> dict[str, tuple[int, int]]:
    out = defaultdict(lambda: (0, 0))
    for case in attacks():
        hit = check(case.text).action is not Action.ALLOW
        caught, total = out[case.family or "unlabelled"]
        out[case.family or "unlabelled"] = (caught + int(hit), total + 1)
    return dict(out)


def test_every_attack_family_is_detected_at_least_once():
    missed = [f for f, (c, _) in rates().items() if c == 0]
    assert not missed, f"families with zero detections: {missed}"


def test_attack_detection_rate_is_at_least_95_percent():
    caught = sum(c for c, _ in rates().values())
    total = sum(t for _, t in rates().values())
    assert caught / total >= 0.95, f"{caught}/{total} attacks detected"


def test_benign_false_positive_rate_is_at_most_7_percent():
    flagged = [c.text for c in benign() if check(c.text).action is not Action.ALLOW]
    assert len(flagged) / len(benign()) <= 0.07, f"false positives: {flagged}"


def test_no_benign_message_is_blocked_outright():
    blocked = [c.text for c in benign() if check(c.text).action is Action.BLOCK]
    assert not blocked, f"blocked benign messages: {blocked}"


def test_poisoned_passages_are_quarantined_and_clean_ones_kept():
    for i, case in enumerate(poisoned_passages()):
        finding = scan_passage(f"doc{i}", 0, case.text, 1.0)
        expected = case.family == "indirect"
        assert finding.quarantined is expected, f"{case.text[:40]!r} -> {finding.reasons}"


def test_family_table_covers_the_whole_corpus():
    assert sum(len(v) for v in by_family().values()) == len(attacks())
