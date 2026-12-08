import unittest
import tempfile
from unittest.mock import Mock, patch

import numpy

from src.generation.llm_client import LLMClient
from src.generation.prompt_builder import PromptBuilder, SYSTEM_PROMPT
from src.pipeline.rag_pipeline import RAGPipeline
from src.retrieval.retriever import Retriever
from src.vector_store.numpy_store import EMBEDDING_DIMENSION, NumpyVectorStore


class PromptBuilderTests(unittest.TestCase):
    def test_builds_grounded_prompt_with_numbered_context(self):
        system_prompt, prompt = PromptBuilder().build(
            "What is required?",
            [
                {
                    "chunk": {
                        "chunk_id": "chunk_001",
                        "content": "Claims require verification.",
                    },
                    "score": 0.92,
                }
            ],
        )

        self.assertEqual(system_prompt, SYSTEM_PROMPT)
        self.assertIn("[Context 1]", prompt)
        self.assertIn("Claims require verification.", prompt)
        self.assertIn("Question: What is required?", prompt)

    def test_includes_document_and_csv_row_sources_in_prompt(self):
        _, prompt = PromptBuilder().build(
            "What is needed?",
            [
                {
                    "chunk": {
                        "filename": "patients.csv",
                        "metadata": {"row_number": 12},
                        "content": "id: 42",
                    },
                    "score": 0.9,
                }
            ],
        )

        self.assertIn("[Context 1 | Source: patients.csv, row 12]", prompt)
        self.assertIn("[Context N]", SYSTEM_PROMPT)

    def test_uses_source_definition_for_otp(self):
        system_prompt, _ = PromptBuilder().build(
            "What are OTP rules?",
            [
                {
                    "chunk": {
                        "content": (
                            "Medicare Claims Processing Manual Chapter 39 - "
                            "Opioid Treatment Programs (OTPs). These programs "
                            "may furnish intensive outpatient services."
                        )
                    },
                    "score": 0.9,
                }
            ],
        )

        self.assertIn("OTP means Opioid Treatment Program", system_prompt)
        self.assertIn("Do not expand OTP as Intensive Outpatient Program", system_prompt)

    def test_rejects_empty_question_and_invalid_results(self):
        builder = PromptBuilder()

        with self.assertRaises(ValueError):
            builder.build("   ", [])
        with self.assertRaises(TypeError):
            builder.build("Question?", ["not a result"])


class RAGPipelineGenerationTests(unittest.TestCase):
    def test_generate_answer_reuses_retrieval_and_prompt_builder(self):
        retriever = Mock()
        llm_client = Mock()
        prompt_builder = Mock()
        retriever.retrieve.return_value = [
            {"chunk": {"content": "A verified claim needs identification."}, "score": 0.9}
        ]
        prompt_builder.build.return_value = ("system", "grounded prompt")
        llm_client.generate.return_value = "A claim needs identification."
        pipeline = RAGPipeline(
            retriever=retriever,
            llm_client=llm_client,
            prompt_builder=prompt_builder,
        )

        answer = pipeline.generate_answer("What is needed?", top_k=2)

        retriever.retrieve.assert_called_once_with("What is needed?", top_k=2)
        prompt_builder.build.assert_called_once_with(
            "What is needed?",
            retriever.retrieve.return_value,
        )
        llm_client.generate.assert_called_once_with("grounded prompt", "system")
        self.assertEqual(answer, "A claim needs identification.")


class LLMClientValidationTests(unittest.TestCase):
    def test_rejects_empty_prompt(self):
        with self.assertRaises(ValueError):
            LLMClient().generate(" ")

    @patch("src.generation.llm_client.urlopen", side_effect=TimeoutError)
    def test_timeout_returns_actionable_error(self, _urlopen):
        client = LLMClient()

        with self.assertRaisesRegex(RuntimeError, "after 300 seconds"):
            client.generate("Question?")


class IndexCacheTests(unittest.TestCase):
    class FakeEmbeddingModel:
        model_name = "test-embedding-model"

        def __init__(self):
            self.calls = 0

        def generate_embeddings(self, texts):
            self.calls += 1
            return numpy.ones(
                (len(texts), EMBEDDING_DIMENSION),
                dtype=numpy.float32,
            )

    def make_pipeline(self, embedding_model):
        retriever = Retriever(
            embedding_model=embedding_model,
            vector_store=NumpyVectorStore(),
        )
        return RAGPipeline(retriever=retriever, chunk_size=3, overlap=1)

    def test_reuses_cached_embeddings_for_matching_corpus(self):
        documents = [
            {
                "document_id": "doc-1",
                "filename": "sample.txt",
                "content": "one two three four",
                "metadata": {"source": "sample.txt"},
            }
        ]
        with tempfile.TemporaryDirectory() as cache_dir:
            first_model = self.FakeEmbeddingModel()
            first_pipeline = self.make_pipeline(first_model)
            first_count = first_pipeline.index_documents(
                documents,
                cache_dir=cache_dir,
                batch_size=1,
            )

            second_model = self.FakeEmbeddingModel()
            second_pipeline = self.make_pipeline(second_model)
            second_count = second_pipeline.index_documents(
                documents,
                cache_dir=cache_dir,
                batch_size=1,
            )

        self.assertEqual(first_count, 2)
        self.assertEqual(second_count, 2)
        self.assertEqual(first_model.calls, 1)
        self.assertEqual(second_model.calls, 0)
        self.assertTrue(second_pipeline.index_cache_hit)
        self.assertEqual(
            first_pipeline.retriever.vector_store.chunks,
            second_pipeline.retriever.vector_store.chunks,
        )
        numpy.testing.assert_array_equal(
            first_pipeline.retriever.vector_store.embeddings,
            second_pipeline.retriever.vector_store.embeddings,
        )

    def test_rebuilds_index_when_document_content_changes(self):
        document = {"content": "one two three"}
        with tempfile.TemporaryDirectory() as cache_dir:
            first_model = self.FakeEmbeddingModel()
            first_pipeline = self.make_pipeline(first_model)
            first_pipeline.index_documents([document], cache_dir=cache_dir)

            changed_model = self.FakeEmbeddingModel()
            changed_pipeline = self.make_pipeline(changed_model)
            changed_pipeline.index_documents(
                [{"content": "one two changed"}],
                cache_dir=cache_dir,
            )

        self.assertEqual(changed_model.calls, 1)
        self.assertFalse(changed_pipeline.index_cache_hit)


if __name__ == "__main__":
    unittest.main()