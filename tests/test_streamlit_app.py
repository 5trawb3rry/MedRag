import unittest
from unittest.mock import patch

import app
from config.settings import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SAMPLE_DATA_DIR,
    SMALL_CSV_FILES,
)


class StreamlitAppHelperTests(unittest.TestCase):
    def test_embedding_model_is_reused_between_pipeline_initializations(self):
        app.get_embedding_model.clear()
        try:
            with patch("app.EmbeddingModel") as embedding_model:
                model = object()
                embedding_model.return_value = model

                first = app.get_embedding_model()
                second = app.get_embedding_model()

            self.assertIs(first, second)
            embedding_model.assert_called_once_with()
        finally:
            app.get_embedding_model.clear()

    def test_load_project_documents_combines_all_configured_sources(self):
        samples = [{"filename": "sample.txt"}]
        processed = [{"filename": "manual.pdf"}]
        csv_rows = [{"filename": "patients.csv"}]

        with patch(
            "app.load_all_documents",
            side_effect=[samples.copy(), processed.copy(), csv_rows.copy()],
        ) as load_documents:
            documents = app.load_project_documents()

        self.assertEqual(documents, samples + processed + csv_rows)
        self.assertEqual(
            load_documents.call_args_list[0].args,
            (SAMPLE_DATA_DIR,),
        )
        self.assertEqual(
            load_documents.call_args_list[1].args,
            (PROCESSED_DATA_DIR,),
        )
        self.assertEqual(
            load_documents.call_args_list[2].kwargs,
            {"file_names": SMALL_CSV_FILES},
        )
        self.assertEqual(load_documents.call_args_list[2].args, (RAW_DATA_DIR,))

    def test_source_label_includes_csv_row_number(self):
        label = app.source_label(
            {
                "filename": "patients.csv",
                "metadata": {"row_number": 12},
            }
        )

        self.assertEqual(label, "patients.csv, row 12")

    def test_duration_formats_hours_minutes_and_seconds(self):
        self.assertEqual(app.format_duration(7), "7s")
        self.assertEqual(app.format_duration(75), "1m 15s")
        self.assertEqual(app.format_duration(3661), "1h 01m")


if __name__ == "__main__":
    unittest.main()
