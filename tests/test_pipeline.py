import unittest
from unittest.mock import Mock, patch

from src.generation.llm_client import LLMClient
from src.generation.prompt_builder import PromptBuilder, SYSTEM_PROMPT
from src.pipeline.rag_pipeline import RAGPipeline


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


if __name__ == "__main__":
    unittest.main()