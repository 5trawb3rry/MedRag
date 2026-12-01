import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.ingestion.document_loader import load_all_documents, load_document
from src.ingestion.pdf_loader import load_pdf


def create_pdf(file_path, text="PDF sample text"):
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), text)
        document.save(file_path)


class DocumentLoaderTests(unittest.TestCase):
    def test_load_txt_using_load_document_returns_dictionary(self):
        with tempfile.TemporaryDirectory() as directory:
            text_path = Path(directory) / "sample.txt"
            text_path.write_text("TXT sample text", encoding="utf-8")

            result = load_document(text_path)

        self.assertIsInstance(result, dict)
        self.assertEqual(result["content"], "TXT sample text")
        self.assertEqual(result["metadata"]["file_type"], "txt")

    def test_load_pdf_using_load_document_returns_dictionary(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "sample.pdf"
            create_pdf(pdf_path)

            result = load_document(pdf_path)

        self.assertIsInstance(result, dict)
        self.assertEqual(result["content"], "PDF sample text")
        self.assertEqual(result["metadata"]["file_type"], "pdf")

    def test_load_document_rejects_unsupported_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            unsupported_path = Path(directory) / "sample.docx"
            unsupported_path.write_text("unsupported", encoding="utf-8")

            with self.assertRaises(ValueError):
                load_document(unsupported_path)

    def test_load_all_documents_returns_txt_and_pdf_dictionaries(self):
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            (directory_path / "sample.txt").write_text("TXT sample text", encoding="utf-8")
            create_pdf(directory_path / "sample.pdf")
            (directory_path / "ignored.md").write_text("ignored", encoding="utf-8")

            results = load_all_documents(directory_path)

        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(isinstance(result, dict) for result in results))
        self.assertEqual(
            {result["filename"] for result in results},
            {"sample.txt", "sample.pdf"},
        )

    def test_load_all_documents_rejects_nonexistent_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_directory = Path(directory) / "missing"

            with self.assertRaises(FileNotFoundError):
                load_all_documents(missing_directory)

    def test_load_all_documents_returns_empty_list_without_supported_files(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "ignored.md").write_text("ignored", encoding="utf-8")

            results = load_all_documents(directory)

        self.assertEqual(results, [])


class LoadPdfTests(unittest.TestCase):
    def test_extracts_text_and_metadata_from_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "sample.pdf"
            create_pdf(pdf_path)

            result = load_pdf(pdf_path)

        self.assertEqual(result["document_id"], "sample")
        self.assertEqual(result["filename"], "sample.pdf")
        self.assertEqual(result["content"], "PDF sample text")
        self.assertEqual(result["metadata"]["file_type"], "pdf")
        self.assertEqual(result["metadata"]["page_count"], 1)

    def test_rejects_non_pdf_files(self):
        with tempfile.TemporaryDirectory() as directory:
            text_path = Path(directory) / "sample.txt"
            text_path.write_text("not a PDF", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Only .pdf files are supported"):
                load_pdf(text_path)


if __name__ == "__main__":
    unittest.main()