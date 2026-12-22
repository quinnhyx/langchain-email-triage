"""Run the unified assistant and print frontend-facing JSON. Nothing is sent."""

import argparse
import json
from pathlib import Path

from assistant.pipeline import EmailAssistant
from rag.email_retriever import DEFAULT_INDEX_DIR


def _save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--email-file", type=Path, required=True,
                        help="UTF-8 JSON with subject, sender, body and optional metadata.")
    parser.add_argument("--persist-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--output", type=Path, help="Save frontend result JSON to a NEW file.")
    parser.add_argument("--audit-output", type=Path, help="Optional separate NEW debug JSON (contains private email/prompt data).")
    args = parser.parse_args(argv)
    paths = [path for path in (args.output, args.audit_output) if path is not None]
    if len({path.resolve() for path in paths}) != len(paths) or any(path.exists() for path in paths):
        parser.error("Output paths must be distinct new files; existing files are never overwritten.")
    try:
        email = json.loads(args.email_file.read_text(encoding="utf-8-sig"))
        with EmailAssistant(persist_dir=args.persist_dir) as assistant:
            result = assistant.process(email)
            text = result.model_dump_json(indent=2)
            if args.output:
                _save(args.output, text)
            if args.audit_output:
                _save(args.audit_output, json.dumps(assistant.last_audit, ensure_ascii=False, indent=2))
            print(text)
        return 0 if result.processing_status == "completed" else 1
    except (OSError, ValueError):
        parser.exit(2, "Could not read email JSON or save the requested output.\n")


if __name__ == "__main__":
    raise SystemExit(main())
