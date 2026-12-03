import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy

import main
from src.embeddings.embedding_model import EmbeddingModel
from src.embeddings.embedding_model import DEFAULT_MODEL_NAME
from src.embeddings.similarity import cosine_similarity


class EmbeddingModelTests(unittest.TestCase):
    def test_constructor_loads_and_stores_sentence_transformer(self):
        model = MagicMock()
        transformer_class = MagicMock(return_value=model)
        transformer_module = types.ModuleType("sentence_transformers")
        transformer_module.SentenceTransformer = transformer_class

        with patch.dict(sys.modules, {"sentence_transformers": transformer_module}):
            embedding_model = EmbeddingModel("test-model")

        transformer_class.assert_called_once_with("test-model")
        self.assertIs(embedding_model.model, model)
        self.assertEqual(embedding_model.model_name, "test-model")

    def test_constructor_saves_default_model_to_local_cache(self):
        model = MagicMock()
        transformer_class = MagicMock(return_value=model)
        transformer_module = types.ModuleType("sentence_transformers")
        transformer_module.SentenceTransformer = transformer_class

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "models" / "embedding"
            with (
                patch(
                    "src.embeddings.embedding_model.DEFAULT_MODEL_CACHE_DIR",
                    cache_path,
                ),
                patch.dict(sys.modules, {"sentence_transformers": transformer_module}),
            ):
                embedding_model = EmbeddingModel()

            transformer_class.assert_called_once_with(DEFAULT_MODEL_NAME)
            model.save.assert_called_once_with(str(cache_path))
            self.assertEqual(embedding_model.model_path, cache_path)

    def test_constructor_loads_existing_model_cache_without_downloading(self):
        model = MagicMock()
        transformer_class = MagicMock(return_value=model)
        transformer_module = types.ModuleType("sentence_transformers")
        transformer_module.SentenceTransformer = transformer_class

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "embedding"
            cache_path.mkdir()
            (cache_path / "modules.json").touch()
            with (
                patch(
                    "src.embeddings.embedding_model.DEFAULT_MODEL_CACHE_DIR",
                    cache_path,
                ),
                patch.dict(sys.modules, {"sentence_transformers": transformer_module}),
            ):
                EmbeddingModel()

        transformer_class.assert_called_once_with(
            str(cache_path),
            local_files_only=True,
        )
        model.save.assert_not_called()

    def test_generate_embeddings_returns_numpy_array(self):
        model = MagicMock()
        model.encode.return_value = [[1.0, 0.0], [0.0, 1.0]]
        embedding_model = EmbeddingModel.__new__(EmbeddingModel)
        embedding_model.model = model

        result = embedding_model.generate_embeddings(["first", "second"])

        self.assertIsInstance(result, numpy.ndarray)
        numpy.testing.assert_array_equal(result, [[1.0, 0.0], [0.0, 1.0]])
        model.encode.assert_called_once_with(
            ["first", "second"],
            convert_to_numpy=True,
        )

    def test_empty_list_returns_empty_matrix_without_encoding(self):
        model = MagicMock()
        model.get_sentence_embedding_dimension.return_value = 384
        embedding_model = EmbeddingModel.__new__(EmbeddingModel)
        embedding_model.model = model

        result = embedding_model.generate_embeddings([])

        self.assertIsInstance(result, numpy.ndarray)
        self.assertEqual(result.shape, (0, 384))
        model.encode.assert_not_called()

    def test_rejects_non_list_inputs(self):
        embedding_model = EmbeddingModel.__new__(EmbeddingModel)

        for texts in ("text", ("text",), None):
            with self.subTest(texts=texts):
                with self.assertRaises(TypeError):
                    embedding_model.generate_embeddings(texts)

    def test_rejects_non_string_items(self):
        embedding_model = EmbeddingModel.__new__(EmbeddingModel)

        with self.assertRaisesRegex(TypeError, "only strings"):
            embedding_model.generate_embeddings(["text", 1])

    def test_process_question_displays_retrieved_chunks_and_answer(self):
        pipeline = MagicMock()
        pipeline.query.return_value = [
            {
                "chunk": {
                    "chunk_id": "chunk_001",
                    "content": "Claims require verification.",
                    "filename": "claims.pdf",
                },
                "score": 0.92,
            },
            {
                "chunk": {
                    "chunk_id": "chunk_002",
                    "content": "Coverage must be confirmed.",
                    "filename": "coverage.pdf",
                    "metadata": {"row_number": 12},
                },
                "score": 0.81,
            },
            {
                "chunk": {
                    "chunk_id": "chunk_003",
                    "content": "Submit complete forms.",
                    "filename": "forms.pdf",
                },
                "score": 0.75,
            },
        ]
        pipeline.prompt_builder.build.return_value = ("system", "prompt")
        pipeline.llm_client.generate.return_value = "Verification is needed."
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            main.process_question(pipeline, "What is required?", top_k=3)

        displayed = output.getvalue()
        pipeline.query.assert_called_once_with("What is required?", top_k=3)
        pipeline.prompt_builder.build.assert_called_once()
        pipeline.llm_client.generate.assert_called_once_with("prompt", "system")
        self.assertIn("Retrieved 3 relevant chunks.", displayed)
        self.assertIn("Claims require verification.", displayed)
        self.assertIn("Coverage must be confirmed.", displayed)
        self.assertIn("Submit complete forms.", displayed)
        self.assertIn("score: 0.9200 | source: claims.pdf", displayed)
        self.assertIn("source: coverage.pdf, row 12", displayed)
        self.assertIn("Answer:", displayed)


class TerminalColorTests(unittest.TestCase):
    def test_colorize_adds_color_for_terminal_output(self):
        with (
            patch("main.os.getenv", return_value=None),
            patch("main.sys.stdout") as stdout,
        ):
            stdout.isatty.return_value = True
            result = main.colorize("RAG", "1;36")

        self.assertEqual(result, "\033[1;36mRAG\033[0m")

    def test_colorize_uses_plain_text_without_terminal_or_with_no_color(self):
        with patch("main.sys.stdout") as stdout:
            stdout.isatty.return_value = False
            self.assertEqual(main.colorize("RAG", "1;36"), "RAG")

        with (
            patch("main.os.getenv", return_value="1"),
            patch("main.sys.stdout") as stdout,
        ):
            stdout.isatty.return_value = True
            self.assertEqual(main.colorize("RAG", "1;36"), "RAG")


class CosineSimilarityTests(unittest.TestCase):
    def test_converts_sequences_and_computes_cosine_similarity(self):
        self.assertAlmostEqual(
            cosine_similarity([1, 0], (1, 1)),
            1 / (2 ** 0.5),
        )

    def test_rejects_vectors_with_different_shapes(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            cosine_similarity([1, 2], [1])

    def test_rejects_non_one_dimensional_inputs(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            cosine_similarity([[1, 2]], [[1, 2]])

    def test_rejects_nan_and_infinite_values(self):
        for invalid_value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(invalid_value=invalid_value):
                with self.assertRaisesRegex(ValueError, "NaN or infinite"):
                    cosine_similarity([invalid_value, 1], [1, 1])

    def test_returns_zero_for_a_zero_vector(self):
        self.assertEqual(cosine_similarity([0, 0], [1, 2]), 0.0)


if __name__ == "__main__":
    unittest.main()