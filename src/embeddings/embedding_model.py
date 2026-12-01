import numpy


class EmbeddingModel:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)

    def generate_embeddings(self, texts):
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings.")
        if not all(isinstance(text, str) for text in texts):
            raise TypeError("texts must contain only strings.")

        if not texts:
            dimension = self.model.get_sentence_embedding_dimension()
            return numpy.empty((0, dimension), dtype=numpy.float32)

        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return numpy.asarray(embeddings)