from src.pipeline.rag_pipeline import RAGPipeline
from src.ingestion.document_loader import load_all_documents


def main():
    documents = load_all_documents("data/sample")

    pipeline = RAGPipeline(
        chunk_size=200,
        overlap=40
    )

    total_chunks = pipeline.index_documents(documents)

    print(f"Indexed {total_chunks} chunks.")

    results = pipeline.query(
        "What information is required for insurance claims?",
        top_k=3
    )

    print("\nRetrieved Results:\n")

    for result in results:
        print("Content:", result["chunk"]["content"])
        print("Score:", result["score"])
        print("-" * 50)


if __name__ == "__main__":
    main()