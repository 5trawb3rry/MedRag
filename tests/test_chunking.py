import contextlib
import io
import unittest
from unittest.mock import Mock

from main import get_chunk_settings, index_documents_with_progress
from src.chunking.text_chunking import chunk_document


class ChunkDocumentTests(unittest.TestCase):
    def test_splits_words_with_overlap_and_preserves_document_metadata(self):
        document = {
            "document_id": "doc-1",
            "filename": "sample.txt",
            "content": "one two three four five",
            "metadata": {"source": "sample.txt", "file_type": "txt"},
        }

        chunks = chunk_document(document, chunk_size=3, overlap=1)

        self.assertEqual(
            [chunk["content"] for chunk in chunks],
            ["one two three", "three four five"],
        )
        self.assertTrue(all(len(chunk["content"].split()) <= 3 for chunk in chunks))
        self.assertTrue(all(chunk["document_id"] == "doc-1" for chunk in chunks))
        self.assertTrue(all(chunk["filename"] == "sample.txt" for chunk in chunks))
        self.assertTrue(all(chunk["metadata"] == document["metadata"] for chunk in chunks))
        chunk_ids = [chunk["chunk_id"] for chunk in chunks]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))

    def test_empty_or_whitespace_document_returns_no_chunks(self):
        for content in ("", " \t\n "):
            with self.subTest(content=content):
                self.assertEqual(chunk_document({"content": content}), [])

    def test_default_chunk_size_and_overlap(self):
        words = [f"word{index}" for index in range(500)]

        chunks = chunk_document({"content": " ".join(words)})

        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]["content"].split()), 400)
        self.assertEqual(len(chunks[1]["content"].split()), 180)

    def test_rejects_invalid_chunk_sizes(self):
        for chunk_size in (0, -1):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaises(ValueError):
                    chunk_document({"content": "one"}, chunk_size=chunk_size, overlap=0)

        for chunk_size in (1.5, True, "2"):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaises(TypeError):
                    chunk_document({"content": "one"}, chunk_size=chunk_size, overlap=0)

    def test_rejects_invalid_overlap_values(self):
        for overlap in (-1, 3):
            with self.subTest(overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_document({"content": "one two three"}, chunk_size=3, overlap=overlap)

        for overlap in (1.5, True, "1"):
            with self.subTest(overlap=overlap):
                with self.assertRaises(TypeError):
                    chunk_document({"content": "one two three"}, chunk_size=3, overlap=overlap)

    def test_chunk_settings_use_defaults(self):
        self.assertEqual(get_chunk_settings(), (400, 80))

    def test_indexing_progress_reports_chunks_and_eta(self):
        pipeline = Mock()
        pipeline.index_cache_hit = False

        def fake_index_documents(
            documents,
            cache_dir,
            batch_size,
            progress_callback,
        ):
            indexed_chunks = 0
            for start in range(0, len(documents), batch_size):
                indexed_chunks += len(documents[start : start + batch_size])
                progress_callback(indexed_chunks, 1.0)
            return indexed_chunks

        pipeline.index_documents.side_effect = fake_index_documents
        documents = [{"content": str(index)} for index in range(5)]
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            indexed = index_documents_with_progress(
                pipeline,
                documents,
                estimated_chunks=5,
                batch_size=2,
            )

        self.assertEqual(indexed, 5)
        pipeline.index_documents.assert_called_once()
        self.assertIn("100.0%", output.getvalue())
        self.assertIn("ETA", output.getvalue())


if __name__ == "__main__":
    unittest.main()