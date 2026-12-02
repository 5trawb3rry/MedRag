import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.ingestion.csv_loader import load_csv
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

    def test_load_csv_using_load_document_returns_row_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "patients.csv"
            csv_path.write_text(
                "id,name,empty\n1,Patient One,\n2,Patient Two,value\n",
                encoding="utf-8",
            )

            results = load_document(csv_path)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["document_id"], "patients-row-2")
        self.assertEqual(results[0]["content"], "id: 1\nname: Patient One")
        self.assertEqual(results[0]["metadata"]["file_type"], "csv")
        self.assertEqual(results[0]["metadata"]["row_number"], 2)
        self.assertEqual(results[1]["content"], "id: 2\nname: Patient Two\nempty: value")

    def test_load_document_rejects_unsupported_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            unsupported_path = Path(directory) / "sample.docx"
            unsupported_path.write_text("unsupported", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "csv"):
                load_document(unsupported_path)

    def test_load_all_documents_returns_text_pdf_and_csv_row_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            (directory_path / "sample.txt").write_text("TXT sample text", encoding="utf-8")
            create_pdf(directory_path / "sample.pdf")
            (directory_path / "sample.csv").write_text(
                "id,value\n1,first\n2,second\n",
                encoding="utf-8",
            )
            (directory_path / "ignored.md").write_text("ignored", encoding="utf-8")

            results = load_all_documents(directory_path)

        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 4)
        self.assertTrue(all(isinstance(result, dict) for result in results))
        self.assertEqual(
            {result["metadata"]["file_type"] for result in results},
            {"txt", "pdf", "csv"},
        )
        self.assertEqual(
            sum(result["metadata"]["file_type"] == "csv" for result in results),
            2,
        )

    def test_load_all_documents_can_filter_file_names(self):
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            (directory_path / "patients.csv").write_text(
                "id\n1\n",
                encoding="utf-8",
            )
            (directory_path / "claims.csv").write_text(
                "id\n2\n",
                encoding="utf-8",
            )

            results = load_all_documents(directory_path, file_names=("patients.csv",))

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["filename"], "patients.csv")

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


class LoadCsvTests(unittest.TestCase):
    def test_rejects_non_csv_files(self):
        with tempfile.TemporaryDirectory() as directory:
            text_path = Path(directory) / "sample.txt"
            text_path.write_text("not a CSV", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Only .csv files are supported"):
                load_csv(text_path)


if __name__ == "__main__":
    unittest.main()