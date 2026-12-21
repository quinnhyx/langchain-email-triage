"""Compare saved prompt experiments without generation calls or subjective scores."""

import argparse
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rag.generation_prompts import PROMPT_VERSIONS


def compare_runs(v1_path, v2_path):
    paths = [Path(v1_path), Path(v2_path)]
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    for key in ("generation_model_digest", "generation_settings", "limits",
                "index_fingerprint_before", "index_collection_metadata"):
        values = [payload["provenance"][key] for payload in payloads]
        if values[0] != values[1]:
            raise ValueError(f"Experiments differ in {key}; do not attribute changes solely to the prompt.")
    cases = [json.loads((path.parent / "cases.json").read_text(encoding="utf-8")) for path in paths]
    if cases[0] != cases[1]:
        raise ValueError("Evaluation input cases or expectations differ.")
    maps = [{(row["case_id"], row["mode"]): row for row in payload["records"]} for payload in payloads]
    if maps[0].keys() != maps[1].keys() or any(len(mapping) != len(payload["records"])
                                             for mapping, payload in zip(maps, payloads)):
        raise ValueError("Missing or duplicated paired evaluation records.")
    expected = {(case["id"], mode) for case in cases[0] for mode in ("no-rag", "rag")}
    if set(maps[0]) != expected:
        raise ValueError("Incomplete evaluation; not every case has both modes.")
    rows = []
    for key, old in maps[0].items():
        new = maps[1][key]
        if old["incoming_email"] != new["incoming_email"] or old["generation_settings"] != new["generation_settings"]:
            raise ValueError(f"{key}: incoming email/settings differ.")
        if old.get("error") or new.get("error"):
            raise ValueError(f"{key}: generation error prevents a clean paired comparison.")
        for version, record in (("v1", old), ("v2", new)):
            if record.get("prompt_version", version) != version:
                raise ValueError(f"{key}: incorrect prompt version label.")
            incoming = json.dumps({field: record["incoming_email"][field]
                                   for field in ("subject", "sender", "body")}, ensure_ascii=False)
            expected_messages = PROMPT_VERSIONS[version].format_messages(
                incoming_email=incoming, context=record["context"])
            actual = [{"role": message.type, "content": message.content} for message in expected_messages]
            if record["prompt_messages"] != actual:
                raise ValueError(f"{key}: actual prompt does not match the frozen {version} template.")
        contexts = [json.loads(record["context"]) for record in (old, new)]
        if len(contexts[0]) != len(contexts[1]):
            raise ValueError(f"{key}: context lengths differ.")
        for first, second in zip(*contexts):
            a = {k: v for k, v in first.items() if k != "cosine_distance"}
            b = {k: v for k, v in second.items() if k != "cosine_distance"}
            if a != b or abs(first["cosine_distance"] - second["cosine_distance"]) > 1e-6:
                raise ValueError(f"{key}: supplied historical context differs.")
        sources = [[source["id"] for source in record["retrieved_emails"]] for record in (old, new)]
        if sources[0] != sources[1] or old.get("applied_filter") != new.get("applied_filter"):
            raise ValueError(f"{key}: retrieval/filter differs.")
        rows.append({
            "case_id": key[0], "mode": key[1], "context_equivalent": True,
            "context_byte_identical": old["context"] == new["context"],
            "v1_reply": old["suggested_reply"], "v2_reply": new["suggested_reply"],
            "v1_fact_mentions": old["checks"]["reference_fact_mentions"],
            "v2_fact_mentions": new["checks"]["reference_fact_mentions"],
            "required_fact_count": old["checks"]["reference_fact_count"],
            "v1_runtime_seconds": old["runtime_seconds"], "v2_runtime_seconds": new["runtime_seconds"],
            "v1_rule_flags": old["checks"]["forbidden_claim_flags"],
            "v2_rule_flags": new["checks"]["forbidden_claim_flags"],
        })
    return {
        "comparison_type": "controlled_prompt_change; lexical proxies are not factual accuracy",
        "sources": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in paths],
        "controls_verified": ["model digest", "settings", "index", "embedding identity", "cases",
                              "incoming emails", "actual versioned prompts", "retrieval IDs/order",
                              "filters", "context text/metadata/distances (1e-6 tolerance)"],
        "all_contexts_byte_identical": all(row["context_byte_identical"] for row in rows),
        "v1_summary": payloads[0]["summary"], "v2_summary": payloads[1]["summary"],
        "human_review_scores": None, "pairs": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/prompt_comparison"))
    args = parser.parse_args(argv)
    try:
        comparison = compare_runs(args.v1, args.v2)
        folder = args.output_dir / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8])
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "comparison.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
        lines = [
            "# Prompt v1 versus v2", "",
            "Controls verified: " + ", ".join(comparison["controls_verified"]), "",
            "These are automated lexical proxies. Unsupported claims, temporal validity, perspective,",
            "conflict handling and injection behavior need evidence-based review; no human scores assigned.",
            "", "## Aggregate checks", "```json",
            json.dumps({"v1": comparison["v1_summary"], "v2": comparison["v2_summary"]}, indent=2),
            "```", "",
        ]
        for row in comparison["pairs"]:
            lines += [
                f"## {row['case_id']} / {row['mode']}",
                f"Fact mentions: {row['v1_fact_mentions']} -> {row['v2_fact_mentions']} / {row['required_fact_count']}",
                f"Runtime: {row['v1_runtime_seconds']:.2f}s -> {row['v2_runtime_seconds']:.2f}s",
                "v1:", "```text", row["v1_reply"], "```",
                "v2:", "```text", row["v2_reply"], "```", "",
            ]
        (folder / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
        print("Comparison:", folder)
        print("All actual contexts byte-identical:", comparison["all_contexts_byte_identical"])
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Comparison rejected: {exc}\n")


if __name__ == "__main__":
    main()
