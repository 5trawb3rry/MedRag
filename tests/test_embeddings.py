import contextlib
import io
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy

import main
from src.embeddings.embedding_model import EmbeddingModel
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

    def test_main_displays_embedding_shape_and_preview(self):
        pipeline = MagicMock()
        pipeline.query.return_value = [
            {
                "chunk": {
                    "chunk_id": "chunk_001",
                    "content": "Claims require verification.",
                },
                "score": 0.92,
            }
        ]
        pipeline.prompt_builder.build.return_value = ("system", "prompt")
        pipeline.llm_client.generate.return_value = "Verification is needed."
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            main.process_question(pipeline, "What is required?", top_k=2)

        displayed = output.getvalue()
        pipeline.query.assert_called_once_with("What is required?", top_k=2)
        pipeline.prompt_builder.build.assert_called_once()
        pipeline.llm_client.generate.assert_called_once_with("prompt", "system")
        self.assertIn("Retrieved 1 relevant chunks.", displayed)
        self.assertNotIn("Claims require verification.", displayed)
        self.assertIn("Answer:", displayed)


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