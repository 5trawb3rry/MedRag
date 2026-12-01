from src.ingestion.document_loader import load_all_txt
from src.ingestion.pdf_loader import load_pdf

def main():

    print("=" * 40)
    print("       DOCUMENT INGESTION")
    print("=" * 40)

    documents = load_all_txt("data/sample")

    print(f"\nSuccessfully loaded {len(documents)} documents!\n")

    for index, document in enumerate(documents, start=1):

        print(f"Document {index}:")
        print(f"ID: {document['document_id']}")
        print(f"Filename: {document['filename']}")
        print(f"Content length: {len(document['content'])} characters")
        print("-" * 40)

    loaded_pdf = load_pdf()
    print(f"PDF Document:")
    print(f"ID: {loaded_pdf['document_id']}")
    print(f"Filename: {loaded_pdf['filename']}")
    print(f"Content length: {len(loaded_pdf['content'])} characters")
    print(f"Page count: {loaded_pdf['metadata']['page_count']}")
    print("-" * 40)


if __name__ == "__main__":
    main()