from time import monotonic

from src.chunking.text_chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    chunk_document,
)
from src.embeddings.embedding_model import DEFAULT_MODEL_NAME
from src.generation.llm_client import LLMClient
from src.generation.prompt_builder import PromptBuilder, SYSTEM_PROMPT
from src.pipeline.index_cache import IndexCache
from src.retrieval.retriever import Retriever


class RAGPipeline:
    def __init__(
        self,
        retriever=None,
        chunk_size=DEFAULT_CHUNK_SIZE,
        overlap=DEFAULT_OVERLAP,
        llm_client=None,
        prompt_builder=None,
        index_cache_dir=None,
    ):
        self.retriever = retriever if retriever is not None else Retriever()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.llm_client = llm_client if llm_client is not None else LLMClient()
        self.prompt_builder = (
            prompt_builder if prompt_builder is not None else PromptBuilder()
        )
        self.index_cache_dir = index_cache_dir
        self.index_cache_hit = False

    def index_documents(
        self,
        documents,
        cache_dir=None,
        batch_size=128,
        progress_callback=None,
    ):
        if not isinstance(documents, list):
            raise TypeError("documents must be a list.")
        if not all(isinstance(document, dict) for document in documents):
            raise TypeError("Each document must be a dictionary.")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("batch_size must be an integer.")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("progress_callback must be callable.")

        effective_cache_dir = cache_dir or self.index_cache_dir
        self.index_cache_hit = False
        if not documents:
            return 0

        cache = None
        fingerprint = None
        if effective_cache_dir is not None:
            vector_store = self.retriever.vector_store
            if vector_store.chunks:
                raise ValueError(
                    "A cached index can only be loaded into an empty vector store."
                )
            embedding_model_name = getattr(
                self.retriever.embedding_model,
                "model_name",
                DEFAULT_MODEL_NAME,
            )
            cache = IndexCache(
                effective_cache_dir,
                self.chunk_size,
                self.overlap,
                embedding_model_name,
            )
            fingerprint = cache.fingerprint(documents)
            cached_index = cache.load(fingerprint)
            if cached_index is not None:
                chunks, embeddings = cached_index
                vector_store.add(chunks, embeddings)
                self.index_cache_hit = True
                return len(chunks)

        started_at = monotonic()
        total_chunks = 0
        for start in range(0, len(documents), batch_size):
            document_batch = documents[start : start + batch_size]
            chunks = []
            for document in document_batch:
                chunks.extend(
                    chunk_document(
                        document,
                        chunk_size=self.chunk_size,
                        overlap=self.overlap,
                    )
                )

            if chunks:
                self.retriever.add_chunks(chunks)
                total_chunks += len(chunks)
            if progress_callback is not None:
                progress_callback(total_chunks, monotonic() - started_at)

        if cache is not None and fingerprint is not None and total_chunks:
            cache.save(
                fingerprint,
                self.retriever.vector_store.chunks,
                self.retriever.vector_store.embeddings,
            )

        return total_chunks

    def query(self, question, top_k=3):
        return self.retriever.retrieve(question, top_k=top_k)

    def generate_answer(self, question, top_k=3):
        results = self.query(question, top_k=top_k)
        system_prompt, prompt = self.prompt_builder.build(question, results)
        return self.llm_client.generate(prompt, system_prompt)