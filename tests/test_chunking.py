import unittest
from unittest.mock import patch

from main import get_chunk_settings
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
        words = [f"word{index}" for index in range(250)]

        chunks = chunk_document({"content": " ".join(words)})

        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]["content"].split()), 200)
        self.assertEqual(len(chunks[1]["content"].split()), 90)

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

    def test_prompt_accepts_defaults(self):
        with patch("builtins.input", side_effect=["d", "d"]):
            self.assertEqual(get_chunk_settings(), (200, 40))

    def test_prompt_reasks_for_overlap_outside_chunk_size(self):
        with patch("builtins.input", side_effect=["20", "d", "5"]):
            self.assertEqual(get_chunk_settings(), (20, 5))


if __name__ == "__main__":
    unittest.main()