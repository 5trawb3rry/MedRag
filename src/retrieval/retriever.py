from src.embeddings.embedding_model import EmbeddingModel
from src.vector_store.vector_store import NumpyVectorStore


class Retriever:
    def __init__(self, embedding_model=None, vector_store=None):
        self.embedding_model = (
            embedding_model if embedding_model is not None else EmbeddingModel()
        )
        self.vector_store = (
            vector_store if vector_store is not None else NumpyVectorStore()
        )

    def add_chunks(self, chunks):
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list of dictionaries.")
        if not all(isinstance(chunk, dict) for chunk in chunks):
            raise TypeError("Each chunk must be a dictionary.")

        texts = [chunk.get("content") for chunk in chunks]
        embeddings = self.embedding_model.generate_embeddings(texts)
        self.vector_store.add(chunks, embeddings)

    def retrieve(self, query, top_k=3):
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if not query.strip():
            raise ValueError("query must not be empty.")

        query_embedding = self.embedding_model.generate_embeddings([query])[0]
        return self.vector_store.search(query_embedding, top_k=top_k)