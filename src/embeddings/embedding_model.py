from pathlib import Path

import numpy


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_CACHE_DIR = (
    Path(__file__).resolve().parents[2] / "models" / "all-MiniLM-L6-v2"
)


class EmbeddingModel:
    def __init__(self, model_name=DEFAULT_MODEL_NAME, model_cache_dir=None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        if model_cache_dir is None and model_name == DEFAULT_MODEL_NAME:
            model_cache_dir = DEFAULT_MODEL_CACHE_DIR

        self.model_path = (
            Path(model_cache_dir) if model_cache_dir is not None else None
        )
        if self.model_path is not None and (self.model_path / "modules.json").is_file():
            self.model = SentenceTransformer(
                str(self.model_path),
                local_files_only=True,
            )
        else:
            self.model = SentenceTransformer(self.model_name)
            if self.model_path is not None:
                self.model_path.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(str(self.model_path))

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