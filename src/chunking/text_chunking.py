from uuid import uuid4


DEFAULT_CHUNK_SIZE = 400
DEFAULT_OVERLAP = 80


def chunk_document(document, chunk_size=DEFAULT_CHUNK_SIZE, overlap=DEFAULT_OVERLAP):
    """Split document text into overlapping word-based chunks."""
    if not isinstance(document, dict):
        raise TypeError("document must be a dictionary.")

    content = document.get("content")
    if not isinstance(content, str):
        raise TypeError("document content must be a string.")

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise TypeError("overlap must be an integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    words = content.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = document.copy()
        chunk["content"] = " ".join(words[start:end])
        chunk["chunk_id"] = str(uuid4())
        chunks.append(chunk)

        if end == len(words):
            break
        start = end - overlap

    return chunks


def estimate_chunk_count(documents, chunk_size, overlap):
    step = chunk_size - overlap
    count = 0
    for document in documents:
        word_count = len(str(document.get("content", "")).split())
        if word_count:
            count += max(1, (word_count - overlap + step - 1) // step)
    return count
