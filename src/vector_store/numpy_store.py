import numpy

from src.embeddings.similarity import cosine_similarity


EMBEDDING_DIMENSION = 384


class NumpyVectorStore:
    def __init__(self):
        self.chunks = []
        self.embeddings = numpy.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=numpy.float32,
        )

    def add(self, chunks, embeddings):
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list of dictionaries.")
        if not all(isinstance(chunk, dict) for chunk in chunks):
            raise TypeError("Each chunk must be a dictionary.")
        if not isinstance(embeddings, numpy.ndarray):
            raise TypeError("embeddings must be a NumPy array.")
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a two-dimensional array.")
        if embeddings.shape[0] != len(chunks):
            raise ValueError("The number of chunks must match the number of embeddings.")
        if embeddings.shape[1] != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Embeddings must have {EMBEDDING_DIMENSION} dimensions."
            )
        if not numpy.issubdtype(embeddings.dtype, numpy.number) or numpy.iscomplexobj(
            embeddings
        ):
            raise TypeError("embeddings must contain real numeric values.")
        if not numpy.isfinite(embeddings).all():
            raise ValueError("embeddings must contain only finite values.")

        updated_embeddings = numpy.concatenate(
            (self.embeddings, embeddings),
            axis=0,
        )
        self.chunks.extend(chunks)
        self.embeddings = updated_embeddings

    def search(self, query_embedding, top_k=3):
        if isinstance(top_k, (bool, numpy.bool_)) or not isinstance(
            top_k, (int, numpy.integer)
        ):
            raise TypeError("top_k must be an integer.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        try:
            query_embedding = numpy.asarray(query_embedding, dtype=float)
        except (TypeError, ValueError) as error:
            raise TypeError("query_embedding must contain numeric values.") from error

        if query_embedding.ndim != 1:
            raise ValueError("query_embedding must be one-dimensional.")
        if query_embedding.shape != (EMBEDDING_DIMENSION,):
            raise ValueError(
                f"query_embedding must have {EMBEDDING_DIMENSION} dimensions."
            )
        if not numpy.isfinite(query_embedding).all():
            raise ValueError("query_embedding must contain only finite values.")
        if not self.chunks:
            return []

        scores = [
            cosine_similarity(embedding, query_embedding)
            for embedding in self.embeddings
        ]
        ranked_indices = sorted(
            range(len(scores)),
            key=scores.__getitem__,
            reverse=True,
        )[:top_k]
        return [
            {"chunk": self.chunks[index], "score": scores[index]}
            for index in ranked_indices
        ]