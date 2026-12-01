import unittest
from unittest.mock import Mock

import numpy

from src.retrieval.retriever import Retriever
from src.vector_store.numpy_store import EMBEDDING_DIMENSION


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.embedding_model = Mock()
        self.vector_store = Mock()
        self.retriever = Retriever(self.embedding_model, self.vector_store)

    def test_add_chunks_embeds_content_and_stores_chunks(self):
        chunks = [
            {"chunk_id": "chunk_001", "content": "Claims require verification."},
            {"chunk_id": "chunk_002", "content": "Coverage must be confirmed."},
        ]
        embeddings = numpy.ones((2, EMBEDDING_DIMENSION), dtype=numpy.float32)
        self.embedding_model.generate_embeddings.return_value = embeddings

        self.retriever.add_chunks(chunks)

        self.embedding_model.generate_embeddings.assert_called_once_with(
            [chunk["content"] for chunk in chunks]
        )
        stored_chunks, stored_embeddings = self.vector_store.add.call_args.args
        self.assertIs(stored_chunks, chunks)
        numpy.testing.assert_array_equal(stored_embeddings, embeddings)

    def test_retrieve_embeds_query_and_returns_store_results(self):
        query_embedding = numpy.ones((1, EMBEDDING_DIMENSION), dtype=numpy.float32)
        results = [{"chunk": {"chunk_id": "chunk_001"}, "score": 0.92}]
        self.embedding_model.generate_embeddings.return_value = query_embedding
        self.vector_store.search.return_value = results

        retrieved = self.retriever.retrieve("claims verification", top_k=2)

        self.embedding_model.generate_embeddings.assert_called_once_with(
            ["claims verification"]
        )
        stored_query, search_kwargs = self.vector_store.search.call_args
        numpy.testing.assert_array_equal(stored_query[0], query_embedding[0])
        self.assertEqual(search_kwargs, {"top_k": 2})
        self.assertIs(retrieved, results)

    def test_rejects_non_list_chunks(self):
        with self.assertRaises(TypeError):
            self.retriever.add_chunks(({"content": "text"},))

    def test_rejects_non_dictionary_chunks(self):
        with self.assertRaises(TypeError):
            self.retriever.add_chunks([None])

    def test_rejects_invalid_queries(self):
        for query in (None, 42):
            with self.subTest(query=query):
                with self.assertRaises(TypeError):
                    self.retriever.retrieve(query)

        with self.assertRaises(ValueError):
            self.retriever.retrieve("   ")


if __name__ == "__main__":
    unittest.main()