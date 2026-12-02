from pathlib import Path

from .csv_loader import load_csv


def load_txt(file_path):
    """load a text file and return its content"""

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.suffix.lower() != ".txt":
        raise ValueError(f"Invalid file type: {file_path.suffix}. Only .txt files are supported.")

    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read()

    return {
        "document_id": file_path.stem,
        "filename": file_path.name,
        "content": content,
        "metadata": {
            "file_type": "txt",
            "source": str(file_path)
        }
        
    }

def load_all_txt(directory_path):
    """load all text files in a directory and return their content as a list of documents"""

    directory_path = Path(directory_path)
    if not directory_path.exists() or not directory_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    documents = []
    for file_path in directory_path.glob("*.txt"):
        try:
            document = load_txt(file_path)
            documents.append(document)
        except (FileNotFoundError, ValueError) as error:
            print(f"Skipping file {file_path}: {error}")

    return documents

def load_document(file_path):
    """Load a document, or CSV rows, based on the file extension."""

    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    if extension == ".txt":
        return load_txt(file_path)

    elif extension == ".pdf":
        from .pdf_loader import load_pdf
        return load_pdf(file_path)

    elif extension == ".csv":
        return load_csv(file_path)

    else:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            "Only .txt, .pdf, and .csv files are supported."
        )


def load_all_documents(directory_path, file_names=None):
    """Load supported files in a directory into a list of documents."""

    directory_path = Path(directory_path)
    if not directory_path.exists() or not directory_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    selected_names = None if file_names is None else set(file_names)
    documents = []
    for file_path in directory_path.iterdir():
        if (
            file_path.is_file()
            and file_path.suffix.lower() in {".txt", ".pdf", ".csv"}
            and (selected_names is None or file_path.name in selected_names)
        ):
            try:
                loaded = load_document(file_path)
                if isinstance(loaded, list):
                    documents.extend(loaded)
                else:
                    documents.append(loaded)
            except (FileNotFoundError, ValueError) as error:
                print(f"Skipping file {file_path}: {error}")

    return documents