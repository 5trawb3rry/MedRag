from src.chunking.text_chunking import chunk_document
from src.retrieval.retriever import Retriever


class RAGPipeline:
    def __init__(self, retriever=None, chunk_size=200, overlap=40):
        self.retriever = retriever if retriever is not None else Retriever()
        self.chunk_size = chunk_size
        self.overlap = overlap

    def index_documents(self, documents):
        if not isinstance(documents, list):
            raise TypeError("documents must be a list.")

        if not all(isinstance(document, dict) for document in documents):
            raise TypeError("Each document must be a dictionary.")

        all_chunks = []

        for document in documents:
            chunks = chunk_document(
                document,
                chunk_size=self.chunk_size,
                overlap=self.overlap
            )
            all_chunks.extend(chunks)

        if not all_chunks:
            return 0

        self.retriever.add_chunks(all_chunks)

        return len(all_chunks)

    def query(self, question, top_k=3):
        return self.retriever.retrieve(question, top_k=top_k)