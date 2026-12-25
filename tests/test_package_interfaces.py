"""Installed-runtime contracts; no models, network, or persistent index required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from assistant import (
    AssistantResult, ClassificationDecision, ClassificationOnlyTriage, EmailAssistant,
    LatencySeconds, RetrievedSource, StageError,
)
from email_triage import EmailTriage
from rag import EmailReplyGenerator, EmailRetriever, IncomingEmail
from rag.reply_generator import GENERATION_SETTINGS


class PackageInterfaceTests(unittest.TestCase):
    def test_exports_are_existing_types(self):
        from assistant.pipeline import ClassificationOnlyTriage as original_classifier
        from assistant.schema import AssistantResult as original_result
        from rag.reply_generator import IncomingEmail as original_email
        self.assertIs(ClassificationOnlyTriage, original_classifier)
        self.assertIs(AssistantResult, original_result)
        self.assertIs(IncomingEmail, original_email)
        self.assertEqual(LatencySeconds().total, 0)
        self.assertTrue(RetrievedSource and StageError and EmailAssistant)

    def test_classifier_defaults_omit_transport_and_thinking_overrides(self):
        with patch('email_triage.ChatOllama') as client:
            EmailTriage()
            client.assert_called_once_with(model='qwen3:8b', temperature=0)
        with patch('email_triage.ChatOllama') as client:
            ClassificationOnlyTriage()
            client.assert_called_once_with(model='qwen3:8b', temperature=0)

    def test_classifier_explicit_configuration_preserves_schema_and_one_call(self):
        calls=[]
        def classify(prompt):
            calls.append(prompt)
            return ClassificationDecision(category='personal', action='read', priority='low', reason='FYI')
        llm=MagicMock()
        llm.with_structured_output.return_value=RunnableLambda(classify)
        with patch('email_triage.ChatOllama', return_value=llm) as client:
            classifier=ClassificationOnlyTriage(model_name='qwen3:8b', base_url='http://offline.invalid:11434', reasoning=True)
            result=classifier.analyze('Photos', 'Here are the photos.')
        client.assert_called_once_with(model='qwen3:8b', temperature=0, base_url='http://offline.invalid:11434', reasoning=True)
        self.assertIsInstance(result, ClassificationDecision)
        self.assertEqual(len(calls), 1)
        self.assertNotIn('suggested_reply', ClassificationDecision.model_fields)

    def test_generation_model_configuration_does_not_mutate_defaults(self):
        original=dict(GENERATION_SETTINGS)
        with patch('rag.reply_generator.ChatOllama') as client:
            generator=EmailReplyGenerator(model_name='application-model', base_url='http://offline.invalid:11434')
        self.assertEqual(client.call_args.kwargs, {**original, 'model':'application-model', 'base_url':'http://offline.invalid:11434', 'client_kwargs':{'timeout':180.0}})
        self.assertEqual(generator.prompt_version, 'v1')
        self.assertEqual(GENERATION_SETTINGS, original)
        with patch('rag.reply_generator.ChatOllama') as client:
            EmailReplyGenerator()
        self.assertEqual(client.call_args.kwargs['model'], 'qwen3:8b')
        self.assertFalse(client.call_args.kwargs['reasoning'])
        self.assertEqual(client.call_args.kwargs['num_predict'], 512)

    def test_explicit_collection_and_directory_use_only_injected_embeddings(self):
        class OfflineEmbeddings(Embeddings):
            def embed_documents(self, texts):raise AssertionError('No embedding operation expected')
            def embed_query(self, text):raise AssertionError('No embedding operation expected')
        embeddings=OfflineEmbeddings()
        with tempfile.TemporaryDirectory() as directory:
            client=MagicMock();client.list_collections.return_value=[]
            with patch('rag.email_retriever.check_embedding_model') as check, \
                 patch('rag.email_retriever.chromadb.PersistentClient', return_value=client) as persistent, \
                 patch('rag.email_retriever.Chroma') as chroma:
                retriever=EmailRetriever(Path(directory), model_name='application-embedding',
                                         base_url='http://offline.invalid:11434', collection_name='gmail_account_17', embeddings=embeddings)
                self.assertEqual(persistent.call_args.kwargs['path'], directory)
                self.assertEqual(chroma.call_args.kwargs['collection_name'], 'gmail_account_17')
                self.assertIs(chroma.call_args.kwargs['embedding_function'], embeddings)
                check.assert_not_called()
                retriever.close()
            self.assertFalse((Path(directory)/'chroma.sqlite3').exists())

    def test_manual_generation_is_independent_of_read_classification(self):
        email=IncomingEmail(subject='Question', sender='person@example.invalid', body='Where are we meeting?')
        classifier_llm=MagicMock()
        classifier_llm.with_structured_output.return_value=RunnableLambda(
            lambda prompt: ClassificationDecision(category='personal', action='read', priority='low', reason='Mock'))
        retriever=MagicMock()
        retriever.search_email.return_value=[(Document(id='real-mail-1', page_content='We meet at the west entrance.', metadata={'id':'real-mail-1'}), .2)]
        reply_llm=MagicMock();reply_llm.invoke.return_value=AIMessage(content='We meet at the west entrance.')
        with patch('email_triage.ChatOllama', return_value=classifier_llm):
            decision=ClassificationOnlyTriage().analyze(email.subject, email.body)
        retriever.search_email.assert_not_called();reply_llm.invoke.assert_not_called()
        self.assertEqual(decision.action, 'read')
        reply=EmailReplyGenerator(retriever, llm=reply_llm).generate(email)
        self.assertEqual(reply['prompt_version'], 'v1')
        self.assertEqual(reply['context_source_ids'], ['real-mail-1'])
        reply_llm.invoke.assert_called_once()
        retriever.index.assert_not_called()


if __name__=='__main__':unittest.main()
