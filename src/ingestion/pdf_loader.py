from pathlib import Path


def load_pdf(file_path):
    """load a PDF file and return its content"""

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Invalid file type: {file_path.suffix}. Only .pdf files are supported.")

    try:
        import pymupdf
    except ImportError:
        raise ImportError(
            "PyMuPDF is required to load PDF files. "
            "Install it using 'python -m pip install PyMuPDF'."
        ) from None

    with pymupdf.open(str(file_path)) as document:
        content = "\n".join(page.get_text() for page in document)
        page_count = document.page_count

    return {
        "document_id": file_path.stem,
        "filename": file_path.name,
        "content": content.strip(),
        "metadata": {
            "file_type": "pdf",
            "source": str(file_path),
            "page_count": page_count
        }
        
    }