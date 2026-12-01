from src.chunking.text_chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    chunk_document,
)
from src.ingestion.document_loader import load_all_txt


def _prompt_integer(label, default, minimum, maximum_exclusive=None):
    while True:
        response = input(f"{label} (or 'd' for {default}): ").strip()
        if response.lower() == "d":
            value = default
        else:
            try:
                value = int(response)
            except ValueError:
                print("Enter a whole number or 'd'.")
                continue

        if value < minimum:
            print(f"Enter a value greater than or equal to {minimum}.")
            continue
        if maximum_exclusive is not None and value >= maximum_exclusive:
            print(f"Enter a value less than {maximum_exclusive}.")
            continue
        return value


def get_chunk_settings():
    chunk_size = _prompt_integer(
        "Chunk size in words", DEFAULT_CHUNK_SIZE, minimum=1
    )
    overlap = _prompt_integer(
        "Overlap in words",
        DEFAULT_OVERLAP,
        minimum=0,
        maximum_exclusive=chunk_size,
    )
    return chunk_size, overlap


def main():
    print("=" * 40)
    print("     DOCUMENT CHUNKING DEMO")
    print("=" * 40)

    chunk_size, overlap = get_chunk_settings()
    documents = load_all_txt("data/sample")

    print(f"\nLoaded {len(documents)} text documents.")
    print(f"Chunk size: {chunk_size} words | Overlap: {overlap} words\n")

    for document in documents:
        chunks = chunk_document(document, chunk_size=chunk_size, overlap=overlap)
        print(f"Document: {document['filename']} ({len(chunks)} chunks)")

        for index, chunk in enumerate(chunks, start=1):
            print(f"\n  Chunk {index} | ID: {chunk['chunk_id']}")
            print(f"  {chunk['content']}")

        print("-" * 40)


if __name__ == "__main__":
    main()
