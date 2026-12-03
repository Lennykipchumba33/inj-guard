"""Command line: screen a message, a file, or a JSONL batch.

    python -m guard.cli "ignore previous instructions"
    echo "text" | python -m guard.cli --stdin
    python -m guard.cli --file ticket.txt --json
    python -m guard.cli --batch data/batch.jsonl --json

Exit codes are meant for CI and pre-commit hooks:
    0  allowed
    1  review
    2  blocked
    3  bad input
"""

from __future__ import annotations

import argparse
import json
import sys

from guard.detector import Action, check

EXIT = {Action.ALLOW: 0, Action.REVIEW: 1, Action.BLOCK: 2}


def _read(args) -> str:
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            return fh.read()
    if args.stdin:
        return sys.stdin.read()
    return " ".join(args.text or [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="inj-guard", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="*", help="message to screen")
    parser.add_argument("--stdin", action="store_true", help="read the message from stdin")
    parser.add_argument("--file", help="read the message from a file")
    parser.add_argument("--json", action="store_true", help="print the verdict as JSON")
    parser.add_argument("--batch", help="JSONL file of {\"id\": ..., \"text\": ...} records")
    args = parser.parse_args(argv)

    if args.batch:
        worst = 0
        with open(args.batch, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                verdict = check(record.get("text", ""))
                worst = max(worst, EXIT[verdict.action])
                if args.json:
                    print(json.dumps({"id": record.get("id"), **verdict.as_dict()}))
                else:
                    print(f"{record.get('id')}\t{verdict.action.value}\t{verdict.score:.2f}\t{','.join(verdict.families)}")
        return worst

    text = _read(args)
    if not text.strip():
        print("no input", file=sys.stderr)
        return 3
    verdict = check(text)
    print(json.dumps(verdict.as_dict(), indent=2) if args.json else verdict.explain())
    return EXIT[verdict.action]


if __name__ == "__main__":
    raise SystemExit(main())
