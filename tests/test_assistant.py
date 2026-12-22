"""Offline orchestration tests; existing classifier/retriever/generator stay independent."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from assistant import cli
from assistant.pipeline import ClassificationOnlyTriage, EmailAssistant
from assistant.schema import AssistantResult, ClassificationDecision
from email_triage import EmailAnalysis, TRIAGE_PROMPT
from rag.reply_generator import EmailReplyGenerator


EMAIL = {"subject": "Trip details", "sender": "nina@family.example", "body": "Where are we meeting?",
         "metadata": {"thread_id": "known-thread"}}


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.classifier = MagicMock()
        self.classifier.analyze.return_value = EmailAnalysis(category="personal", priority="medium", action="reply",
                                                              reason="A direct question.", suggested_reply="DISCARD CLASSIFIER DRAFT")
        self.retriever = MagicMock()
        self.document = Document(id="h014", page_content="We meet at the west marina at 9 AM.", metadata={
            "id":"h014", "sender":"eli@family.example", "subject":"Saturday plans", "date":"2026-10-03",
            "thread_id":"known-thread", "content_sha256":"INTERNAL_HASH"})
        self.retriever.search_email.return_value = [(self.document,0.2)]
        self.llm = MagicMock()
        self.llm.invoke.return_value = AIMessage(content="We agreed to meet at the west marina at 9 AM.")
        self.generator = EmailReplyGenerator(self.retriever, llm=self.llm)
        self.assistant = EmailAssistant(classifier=self.classifier,generator=self.generator)

    def test_reply_invokes_existing_rag_once(self):
        result=self.assistant.process(EMAIL)
        self.assertEqual(result.processing_status,'completed')
        self.assertEqual(result.action,'reply')
        self.assertTrue(result.rag_used)
        self.assertEqual(result.generative_llm_invocations,2)
        self.assertEqual(result.suggested_reply,self.llm.invoke.return_value.content)
        self.classifier.analyze.assert_called_once_with(subject=EMAIL['subject'],body=EMAIL['body'])
        self.retriever.search_email.assert_called_once()
        self.llm.invoke.assert_called_once()
        self.assertEqual(self.generator.prompt_version,'v1')

    def check_skipped(self,action):
        self.classifier.analyze.return_value.action=action
        with patch.object(self.generator,'generate',wraps=self.generator.generate) as generate:
            result=self.assistant.process(EMAIL)
        generate.assert_not_called()
        self.retriever.search_email.assert_not_called()
        self.llm.invoke.assert_not_called()
        self.assertEqual(result.processing_status,'completed')
        self.assertIsNone(result.suggested_reply)
        self.assertFalse(result.rag_used)
        self.assertEqual(result.retrieved_sources,[])
        self.assertEqual(result.retrieval_status,'skipped')
        self.assertIsNone(result.latency_seconds.retrieval)
        self.assertIsNone(result.latency_seconds.generation)
        self.assertEqual(result.generative_llm_invocations,1)

    def test_read_skips_rag(self):
        self.check_skipped('read')

    def test_ignore_skips_rag(self):
        self.check_skipped('ignore')

    def test_nonreply_never_constructs_generator_or_retriever(self):
        self.classifier.analyze.return_value.action='read'
        with patch('assistant.pipeline.EmailRetriever') as retriever, patch('assistant.pipeline.EmailReplyGenerator') as generator:
            result=EmailAssistant(classifier=self.classifier).process(EMAIL)
        retriever.assert_not_called()
        generator.assert_not_called()
        self.assertEqual(result.action,'read')

    def test_invalid_input_has_zero_calls(self):
        for email in ({}, {**EMAIL,'body':' '}, {**EMAIL,'sender':None}, {**EMAIL,'metadata':[]}):
            with self.subTest(email=email):
                result=self.assistant.process(email)
                self.assertEqual(result.processing_status,'failed')
                self.assertEqual(result.errors[0].stage,'validation')
                self.assertEqual(result.generative_llm_invocations,0)
                self.assertIsNone(result.action)
        self.classifier.analyze.assert_not_called()
        self.llm.invoke.assert_not_called()

    def test_classification_failure_no_guess_or_fallback(self):
        self.classifier.analyze.side_effect=RuntimeError('PRIVATE_MODEL_ERROR')
        result=self.assistant.process(EMAIL)
        self.assertEqual(result.processing_status,'failed')
        self.assertIsNone(result.action)
        self.assertIsNone(result.suggested_reply)
        self.assertEqual(result.errors[0].stage,'classification')
        self.assertEqual(result.generative_llm_invocations,1)
        self.retriever.search_email.assert_not_called()
        self.llm.invoke.assert_not_called()
        self.assertNotIn('PRIVATE_MODEL_ERROR',result.model_dump_json())
        self.assertIn('PRIVATE_MODEL_ERROR',json.dumps(self.assistant.last_audit))

    def test_invalid_classification_enum_is_a_failure(self):
        self.classifier.analyze.return_value={'category':'new-category','action':'reply','priority':'high','reason':'x'}
        result=self.assistant.process(EMAIL)
        self.assertEqual(result.errors[0].stage,'classification')
        self.assertIsNone(result.action)
        self.retriever.search_email.assert_not_called()

    def test_retrieval_failure_preserves_classification(self):
        self.retriever.search_email.side_effect=RuntimeError('no database')
        result=self.assistant.process(EMAIL)
        self.assertEqual(result.processing_status,'partial_failure')
        self.assertEqual(result.action,'reply')
        self.assertEqual(result.category,'personal')
        self.assertEqual(result.errors[0].stage,'retrieval')
        self.assertEqual(result.retrieval_status,'failed')
        self.assertIsNone(result.suggested_reply)
        self.assertIsNone(result.latency_seconds.generation)
        self.assertEqual(result.generative_llm_invocations,1)
        self.llm.invoke.assert_not_called()

    def test_missing_default_index_does_not_create_a_database(self):
        generator=EmailReplyGenerator(llm=self.llm)
        with tempfile.TemporaryDirectory() as temporary, patch('assistant.pipeline.EmailRetriever') as retriever:
            path=Path(temporary)/'absent'
            assistant=EmailAssistant(classifier=self.classifier,generator=generator,persist_dir=path)
            result=assistant.process(EMAIL)
            self.assertFalse(path.exists())
        retriever.assert_not_called()
        self.assertEqual(result.errors[0].stage,'retrieval')
        self.assertEqual(result.generative_llm_invocations,1)

    def test_generation_failure_preserves_sources_and_no_classifier_draft(self):
        self.llm.invoke.side_effect=RuntimeError('model offline')
        result=self.assistant.process(EMAIL)
        self.assertEqual(result.processing_status,'partial_failure')
        self.assertEqual(result.errors[0].stage,'generation')
        self.assertEqual(result.retrieval_status,'succeeded')
        self.assertEqual(result.retrieved_sources[0].email_id,'h014')
        self.assertIsNone(result.suggested_reply)
        self.assertEqual(result.generative_llm_invocations,2)
        self.llm.invoke.assert_called_once()

    def test_generator_failure_before_inference_counts_no_generation_call(self):
        with patch.object(self.generator,'generate',side_effect=RuntimeError('invalid context')) as generate:
            result=self.assistant.process(EMAIL)
        generate.assert_called_once()
        self.llm.invoke.assert_not_called()
        self.assertEqual(result.generative_llm_invocations,1)
        self.assertEqual(result.errors[0].stage,'generation')
        self.assertIsNotNone(result.latency_seconds.generation)

    def test_empty_retrieval_preserves_empty_context_behavior(self):
        self.retriever.search_email.return_value=[]
        result=self.assistant.process(EMAIL)
        self.assertEqual(result.processing_status,'completed')
        self.assertEqual(result.retrieval_status,'empty')
        self.assertEqual(result.retrieved_sources,[])
        self.assertFalse(result.rag_used)
        self.assertIsNotNone(result.suggested_reply)
        self.assertEqual(result.generative_llm_invocations,2)
        self.assertEqual(self.assistant.last_audit['generation']['result']['context'],'[]')

    def test_metadata_forwarding_and_source_projection(self):
        result=self.assistant.process(EMAIL)
        self.retriever.search_email.assert_called_once_with(
            EMAIL['subject'],EMAIL['body'],k=3,metadata_filter={'thread_id':'known-thread'})
        source=result.retrieved_sources[0]
        self.assertEqual((source.email_id,source.rank,source.cosine_distance),('h014',1,0.2))
        self.assertEqual(source.sender,self.document.metadata['sender'])
        self.assertTrue(source.included_in_context)
        self.assertNotIn('INTERNAL_HASH',result.model_dump_json())
        self.assertNotIn(self.document.page_content,result.model_dump_json())

    def test_result_serialization_timing_and_debug_separation(self):
        result=self.assistant.process(EMAIL)
        decoded=AssistantResult.model_validate_json(result.model_dump_json())
        self.assertEqual(decoded,result)
        for field in ['classification','retrieval','generation','total']:
            self.assertGreaterEqual(getattr(result.latency_seconds,field),0)
        self.assertGreaterEqual(result.latency_seconds.total,
                                sum(getattr(result.latency_seconds,f) for f in ['classification','retrieval','generation']))
        self.assertNotIn('prompt_messages',result.model_dump_json())
        self.assertNotIn('raw_response',result.model_dump_json())
        self.assertNotIn('DISCARD CLASSIFIER DRAFT',result.model_dump_json())
        self.assertIn('prompt_messages',self.assistant.last_audit['generation'])

    def test_injected_components_are_restored_and_not_closed(self):
        self.assistant.process(EMAIL)
        self.assertIs(self.generator.llm,self.llm)
        self.assertIs(self.generator.retriever,self.retriever)
        self.assistant.close()
        self.retriever.close.assert_not_called()
        self.assistant.process(EMAIL)
        self.assertEqual(self.llm.invoke.call_count,2)

    def test_owned_retriever_is_lazy_and_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary)/'chroma.sqlite3').touch()
            with patch('assistant.pipeline.EmailRetriever',return_value=self.retriever) as constructor:
                with EmailAssistant(classifier=self.classifier,generator=EmailReplyGenerator(llm=self.llm),persist_dir=temporary) as assistant:
                    constructor.assert_not_called()
                    result=assistant.process(EMAIL)
                constructor.assert_called_once()
        self.assertEqual(result.processing_status,'completed')
        self.retriever.close.assert_called_once()

    def test_classification_only_adapter_reuses_rules_and_one_invoke(self):
        calls=[]
        def classify(prompt):
            calls.append(prompt.to_messages())
            return ClassificationDecision(category='personal',action='read',priority='low',reason='FYI')
        llm=MagicMock()
        llm.with_structured_output.return_value=RunnableLambda(classify)
        with patch('email_triage.ChatOllama',return_value=llm):
            classifier=ClassificationOnlyTriage()
            result=classifier.analyze('A message','FYI')
        self.assertEqual(len(calls),1)
        self.assertEqual(result.action,'read')
        prefix=TRIAGE_PROMPT.messages[0].prompt.template.partition('SUGGESTED REPLY RULE:')[0]
        self.assertTrue(calls[0][0].content.startswith(prefix))
        self.assertNotIn('SUGGESTED REPLY RULE:',calls[0][0].content)
        self.assertEqual(set(ClassificationDecision.model_fields),set(EmailAnalysis.model_fields)-{'suggested_reply'})
        self.assertIn('SUGGESTED REPLY RULE:',TRIAGE_PROMPT.messages[0].prompt.template)
        self.assertEqual(llm.with_structured_output.call_args.args[0],ClassificationDecision)

    def test_cli_json_and_separate_audit_saving(self):
        result=self.assistant.process(EMAIL)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/'email.json').write_text(json.dumps(EMAIL),encoding='utf-8')
            fake=MagicMock()
            fake.__enter__.return_value=self.assistant
            with patch('assistant.cli.EmailAssistant',return_value=fake), patch.object(self.assistant,'process',return_value=result), redirect_stdout(io.StringIO()) as stdout:
                code=cli.main(['--email-file',str(root/'email.json'),'--output',str(root/'result.json'),
                               '--audit-output',str(root/'debug.json')])
            self.assertEqual(code,0)
            self.assertEqual(json.loads(stdout.getvalue()),result.model_dump(mode='json'))
            self.assertNotIn('prompt_messages',(root/'result.json').read_text())
            self.assertIn('prompt_messages',(root/'debug.json').read_text())
            with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                cli.main(['--email-file',str(root/'email.json'),'--output',str(root/'result.json')])


if __name__=='__main__':
    unittest.main()
