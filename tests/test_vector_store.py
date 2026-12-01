import unittest

import numpy

from src.vector_store.vector_store import EMBEDDING_DIMENSION, NumpyVectorStore


def make_vector(index, value=1.0):
    vector = numpy.zeros(EMBEDDING_DIMENSION, dtype=numpy.float32)
    vector[index] = value
    return vector


class NumpyVectorStoreTests(unittest.TestCase):
    def test_initializes_empty_storage_with_embedding_dimension(self):
        store = NumpyVectorStore()

        self.assertEqual(store.chunks, [])
        self.assertEqual(store.embeddings.shape, (0, EMBEDDING_DIMENSION))

    def test_adds_chunks_and_embeddings_across_calls(self):
        store = NumpyVectorStore()
        chunks = [
            {"chunk_id": "chunk_001", "content": "Claims require verification."},
            {"chunk_id": "chunk_002", "content": "Coverage must be confirmed."},
        ]
        embeddings = numpy.vstack((make_vector(0), make_vector(1)))

        store.add(chunks[:1], embeddings[:1])
        store.add(chunks[1:], embeddings[1:])

        self.assertEqual(store.chunks, chunks)
        numpy.testing.assert_array_equal(store.embeddings, embeddings)

    def test_search_sorts_by_similarity_and_returns_top_k(self):
        store = NumpyVectorStore()
        chunks = [
            {"chunk_id": "chunk_001", "content": "Best match."},
            {"chunk_id": "chunk_002", "content": "Orthogonal match."},
            {"chunk_id": "chunk_003", "content": "Opposite match."},
        ]
        embeddings = numpy.vstack(
            (make_vector(0), make_vector(1), make_vector(0, value=-1.0))
        )
        store.add(chunks, embeddings)

        results = store.search(make_vector(0), top_k=2)

        self.assertEqual(
            [result["chunk"]["chunk_id"] for result in results],
            ["chunk_001", "chunk_002"],
        )
        self.assertAlmostEqual(results[0]["score"], 1.0)
        self.assertAlmostEqual(results[1]["score"], 0.0)

    def test_empty_store_returns_no_results(self):
        store = NumpyVectorStore()

        self.assertEqual(store.search(make_vector(0)), [])

    def test_add_rejects_mismatched_chunk_and_embedding_counts(self):
        store = NumpyVectorStore()

        with self.assertRaisesRegex(ValueError, "number of chunks"):
            store.add([{"chunk_id": "chunk_001"}], numpy.empty((0, EMBEDDING_DIMENSION)))

        self.assertEqual(store.chunks, [])
        self.assertEqual(store.embeddings.shape, (0, EMBEDDING_DIMENSION))

    def test_add_rejects_invalid_embedding_shapes_and_values(self):
        store = NumpyVectorStore()
        chunk = [{"chunk_id": "chunk_001"}]

        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            store.add(chunk, numpy.zeros(EMBEDDING_DIMENSION))
        with self.assertRaisesRegex(ValueError, "384 dimensions"):
            store.add(chunk, numpy.zeros((1, EMBEDDING_DIMENSION - 1)))

        non_finite = numpy.zeros((1, EMBEDDING_DIMENSION))
        non_finite[0, 0] = numpy.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            store.add(chunk, non_finite)

    def test_add_rejects_non_list_chunks_and_non_array_embeddings(self):
        store = NumpyVectorStore()

        with self.assertRaises(TypeError):
            store.add(({"chunk_id": "chunk_001"},), numpy.empty((1, EMBEDDING_DIMENSION)))
        with self.assertRaises(TypeError):
            store.add([{"chunk_id": "chunk_001"}], [[0.0] * EMBEDDING_DIMENSION])
        with self.assertRaises(TypeError):
            store.add([None], numpy.zeros((1, EMBEDDING_DIMENSION)))

    def test_search_rejects_invalid_top_k_values(self):
        store = NumpyVectorStore()

        for top_k in (0, -1):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    store.search(make_vector(0), top_k=top_k)

        for top_k in (1.5, True):
            with self.subTest(top_k=top_k):
                with self.assertRaises(TypeError):
                    store.search(make_vector(0), top_k=top_k)

    def test_search_rejects_incompatible_or_non_finite_queries(self):
        store = NumpyVectorStore()

        with self.assertRaisesRegex(ValueError, "384 dimensions"):
            store.search(numpy.zeros(EMBEDDING_DIMENSION - 1))
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            store.search(numpy.zeros((1, EMBEDDING_DIMENSION)))

        non_finite = make_vector(0)
        non_finite[0] = numpy.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            store.search(non_finite)


if __name__ == "__main__":
    unittest.main()
