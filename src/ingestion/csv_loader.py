import csv
from pathlib import Path


def load_csv(file_path):
    """Load CSV data as one document per non-empty row."""
    file_path = Path(file_path)
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    if file_path.suffix.lower() != ".csv":
        raise ValueError(f"Invalid file type: {file_path.suffix}. Only .csv files are supported.")

    documents = []
    with file_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            return documents

        for row_number, row in enumerate(reader, start=2):
            fields = [
                f"{column.strip()}: {value.strip()}"
                for column, value in row.items()
                if column is not None
                and column.strip()
                and value is not None
                and value.strip()
            ]
            if not fields:
                continue

            documents.append(
                {
                    "document_id": f"{file_path.stem}-row-{row_number}",
                    "filename": file_path.name,
                    "content": "\n".join(fields),
                    "metadata": {
                        "file_type": "csv",
                        "source": str(file_path),
                        "row_number": row_number,
                    },
                }
            )

    return documents
