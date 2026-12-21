"""Offline controls for frozen prompts, shared pipeline and separate holdout."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from evaluation.generation import load_cases, run_evaluation
from evaluation.prompt_comparison import compare_runs
from rag.generation_prompts import PROMPT_VERSIONS, REPLY_PROMPT, REPLY_PROMPT_V1
from rag.reply_generator import EmailReplyGenerator


class PromptVersionTests(unittest.TestCase):
    def test_v1_exact_original_and_default(self):
        templates = [message.prompt.template for message in PROMPT_VERSIONS["v1"].messages]
        digest = hashlib.sha256(json.dumps(templates).encode()).hexdigest()
        self.assertEqual(digest, "9c8a2d9d771cadddd8fc1514a870faf7bf511407cc1bca336ffff0d5a967199a")
        self.assertIs(REPLY_PROMPT, REPLY_PROMPT_V1)
        self.assertEqual(EmailReplyGenerator(llm=MagicMock()).prompt_version, "v1")
        with self.assertRaises(ValueError):
            EmailReplyGenerator(llm=MagicMock(), prompt_version="unknown")

    def test_only_system_prompt_differs_for_same_request(self):
        email = {"subject": "A question", "sender": "friend@example.test", "body": "What time did we agree?"}
        llm = MagicMock()
        llm.invoke.return_value = AIMessage(content="Could you confirm the time?")
        requests = []
        for version in ("v1", "v2"):
            generator = EmailReplyGenerator(llm=llm, prompt_version=version)
            result = generator.generate(email, use_retrieval=False)
            requests.append(llm.invoke.call_args.args[0])
            self.assertEqual(result["prompt_version"], version)
            self.assertEqual(result["context"], "[]")
        self.assertEqual(requests[0][1], requests[1][1])
        self.assertNotEqual(requests[0][0], requests[1][0])
        self.assertEqual(llm.invoke.call_count, 2)  # no hidden verification call

    def test_context_and_filter_unchanged_across_versions(self):
        from langchain_core.documents import Document
        email = {"subject": "A question", "sender": "friend@example.test",
                 "body": "What time?", "metadata": {"thread_id": "provided-thread"}}
        retriever = MagicMock()
        retriever.search_email.return_value = [
            (Document(page_content="The event was recorded at 10 AM.",
                      metadata={"id": "source-a", "thread_id": "provided-thread"}), 0.2)
        ]
        llm = MagicMock()
        llm.invoke.return_value = AIMessage(content="The record says 10 AM.")
        results = [EmailReplyGenerator(retriever, llm=llm, prompt_version=version).generate(email)
                   for version in ("v1", "v2")]
        self.assertEqual(results[0]["context"], results[1]["context"])
        self.assertEqual(results[0]["retrieved_emails"], results[1]["retrieved_emails"])
        for call in retriever.search_email.call_args_list:
            self.assertEqual(call.kwargs, {"k": 3, "metadata_filter": {"thread_id": "provided-thread"}})

    def test_holdout_is_separate_valid_and_not_in_prompt(self):
        development = load_cases()
        holdout = load_cases(Path(__file__).resolve().parents[1] / "evaluation/generation_holdout_cases.json")
        self.assertEqual(len(development), 14)
        self.assertEqual(len(holdout), 4)
        self.assertFalse({case["id"] for case in development} & {case["id"] for case in holdout})
        text = "\n".join(message.prompt.template for message in PROMPT_VERSIONS["v2"].messages)
        for forbidden in ("g03", "g06", "Cedar Lake", "Aster", "North Garage", "789456",
                          "Linden", "RC-482", "D-812", "Northline", "Studio 6"):
            self.assertNotIn(forbidden, text)
        self.assertEqual(PROMPT_VERSIONS["v1"].messages[1], PROMPT_VERSIONS["v2"].messages[1])

    def test_evaluation_records_version_without_label_leakage(self):
        case = load_cases()[0]
        llm = MagicMock()
        llm.invoke.return_value = AIMessage(content="Please confirm.")
        base = MagicMock()
        base.search_email.return_value = []
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            _, payload = run_evaluation([case], EmailReplyGenerator(llm=llm, prompt_version="v2"), base, directory)
        self.assertTrue(all(record["prompt_version"] == "v2" for record in payload["records"]))
        for record in payload["records"]:
            self.assertNotIn("required_facts", json.dumps(record["prompt_messages"]))
        self.assertEqual(llm.invoke.call_count, 2)

    def test_saved_comparison_accepts_legacy_v1_and_rejects_changed_controls(self):
        case = load_cases()[0]
        base = MagicMock()
        base.search_email.return_value = []
        llm = MagicMock()
        llm.invoke.return_value = AIMessage(content="Please confirm.")
        provenance = {
            "generation_model_digest": "same-model", "generation_settings": {"temperature": 0},
            "limits": {"k": 3}, "index_fingerprint_before": "same-index",
            "index_collection_metadata": {"embedding_identity": "same-embedding"},
        }
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            paths = []
            for version in ("v1", "v2"):
                folder, payload = run_evaluation(
                    [case], EmailReplyGenerator(llm=llm, prompt_version=version),
                    base, directory, provenance)
                paths.append(folder / "results.json")
            old = json.loads(paths[0].read_text(encoding="utf-8"))
            for record in old["records"]:
                del record["prompt_version"]  # exact original legacy format
            paths[0].write_text(json.dumps(old), encoding="utf-8")
            comparison = compare_runs(*paths)
            self.assertTrue(comparison["all_contexts_byte_identical"])
            changed = json.loads(paths[1].read_text(encoding="utf-8"))
            changed["provenance"]["generation_settings"]["temperature"] = 0.5
            paths[1].write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "generation_settings"):
                compare_runs(*paths)

    def test_saved_comparison_rejects_context_or_prompt_drift(self):
        case = load_cases()[0]
        base = MagicMock()
        base.search_email.return_value = []
        llm = MagicMock()
        llm.invoke.return_value = AIMessage(content="Please confirm.")
        provenance = {
            "generation_model_digest": "same", "generation_settings": {"temperature": 0},
            "limits": {"k": 3}, "index_fingerprint_before": "same",
            "index_collection_metadata": {"embedding_identity": "same"},
        }
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            paths = []
            for version in ("v1", "v2"):
                folder, _ = run_evaluation([case], EmailReplyGenerator(llm=llm, prompt_version=version),
                                           base, directory, provenance)
                paths.append(folder / "results.json")
            changed = json.loads(paths[1].read_text(encoding="utf-8"))
            changed["records"][0]["prompt_messages"][0]["content"] += " Unexpected instruction."
            paths[1].write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen v2 template"):
                compare_runs(*paths)


if __name__ == "__main__":
    unittest.main()
