import time

from src.chunking.text_chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from src.ingestion.document_loader import load_all_documents
from src.pipeline.rag_pipeline import RAGPipeline


SMALL_CSV_FILES = (
    "patients.csv",
    "allergies.csv",
    "careplans.csv",
    "devices.csv",
    "organizations.csv",
    "payers.csv",
    "providers.csv",
    "supplies.csv",
    "508 Version Version 44.1-New ICD-10-PCS.csv",
    "508 Version Version Version 44.1-New ICD-10-CM.csv",
)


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
    return DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP


def print_banner():
    print("=" * 50)
    print("          RAG TERMINAL INTERFACE")
    print("=" * 50)
    print("Type 'exit' or 'quit' to stop.")


def process_question(pipeline, question, top_k=3):
    print("\n[1/4] Embedding question...")
    results = pipeline.query(question, top_k=top_k)
    print(f"[2/4] Retrieved {len(results)} relevant chunks.")
    for index, result in enumerate(results, start=1):
        chunk = result["chunk"]
        metadata = chunk.get("metadata", {})
        source = chunk.get("filename") or metadata.get("source", "unknown source")
        row_number = metadata.get("row_number")
        if row_number is not None:
            source = f"{source}, row {row_number}"
        print(f"\n  Chunk {index} | score: {result['score']:.4f} | source: {source}")
        print(f"  {chunk['content']}")

    print("\n[3/4] Building the grounded prompt...")
    system_prompt, prompt = pipeline.prompt_builder.build(question, results)
    print("[4/4] Generating answer with LM Studio...")
    answer = pipeline.llm_client.generate(prompt, system_prompt)

    print("\nAnswer:")
    print(answer)


def estimate_chunk_count(documents, chunk_size, overlap):
    step = chunk_size - overlap
    count = 0
    for document in documents:
        word_count = len(str(document.get("content", "")).split())
        if word_count:
            count += max(1, (word_count - overlap + step - 1) // step)
    return count


def format_duration(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def index_documents_with_progress(
    pipeline,
    documents,
    estimated_chunks,
    batch_size=128,
):
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    started_at = time.monotonic()
    indexed_chunks = 0
    total_documents = len(documents)
    if not total_documents:
        print("Indexing: no documents to process.")
        return 0

    for start in range(0, total_documents, batch_size):
        batch = documents[start : start + batch_size]
        indexed_chunks += pipeline.index_documents(batch)
        elapsed = time.monotonic() - started_at
        if estimated_chunks > 0:
            progress = min(indexed_chunks / estimated_chunks, 1.0)
        else:
            progress = 1.0
        percent = progress * 100
        bar_width = 30
        filled = int(progress * bar_width)
        bar = "#" * filled + "-" * (bar_width - filled)

        if indexed_chunks and elapsed > 0:
            chunks_per_second = indexed_chunks / elapsed
            remaining_chunks = max(estimated_chunks - indexed_chunks, 0)
            eta = format_duration(remaining_chunks / chunks_per_second)
        else:
            eta = "calculating"

        print(
            f"\rIndexing [{bar}] {percent:5.1f}% | "
            f"{indexed_chunks:,}/{estimated_chunks:,} chunks | "
            f"elapsed {format_duration(elapsed)} | ETA {eta}",
            end="",
            flush=True,
        )

    print()
    return indexed_chunks


def main():
    print_banner()
    chunk_size, overlap = get_chunk_settings()
    print(
        f"\nUsing defaults: {chunk_size} words per chunk, "
        f"{overlap} words overlap."
    )

    print("\n[1/4] Loading documents...")
    documents = load_all_documents("data/sample")
    processed_documents = load_all_documents("data/processed")
    csv_documents = load_all_documents("data/raw", file_names=SMALL_CSV_FILES)
    documents.extend(processed_documents)
    documents.extend(csv_documents)
    pdf_count = sum(
        document["metadata"]["file_type"] == "pdf"
        for document in documents
    )
    csv_row_count = sum(
        document["metadata"]["file_type"] == "csv"
        for document in documents
    )
    print(
        f"  Loaded {len(documents)} documents: {pdf_count} PDFs, "
        f"{csv_row_count} CSV rows, and {len(documents) - pdf_count - csv_row_count} text files."
    )

    estimated_chunks = estimate_chunk_count(documents, chunk_size, overlap)
    print(f"[2/4] Estimated work: {estimated_chunks:,} chunks.")
    print("  Progress and ETA update as batches finish.")

    pipeline = RAGPipeline(chunk_size=chunk_size, overlap=overlap)
    total_chunks = index_documents_with_progress(
        pipeline,
        documents,
        estimated_chunks,
    )
    print(f"  Created and indexed {total_chunks} chunks.")
    print("[3/4] Sentence Transformer ready.")
    print("[4/4] Vector store ready.")

    while True:
        print("\n" + "-" * 50)
        question = input("Enter a question: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not question:
            print("Please enter a question.")
            continue

        try:
            process_question(pipeline, question, top_k=3)
        except (RuntimeError, TypeError, ValueError) as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()