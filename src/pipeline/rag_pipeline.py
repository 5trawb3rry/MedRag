from src.chunking.text_chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    chunk_document,
)
from src.generation.llm_client import LLMClient
from src.generation.prompt_builder import PromptBuilder, SYSTEM_PROMPT
from src.retrieval.retriever import Retriever


class RAGPipeline:
    def __init__(
        self,
        retriever=None,
        chunk_size=DEFAULT_CHUNK_SIZE,
        overlap=DEFAULT_OVERLAP,
        llm_client=None,
        prompt_builder=None,
    ):
        self.retriever = retriever if retriever is not None else Retriever()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.llm_client = llm_client if llm_client is not None else LLMClient()
        self.prompt_builder = (
            prompt_builder if prompt_builder is not None else PromptBuilder()
        )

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

    def generate_answer(self, question, top_k=3):
        results = self.query(question, top_k=top_k)
        system_prompt, prompt = self.prompt_builder.build(question, results)
        return self.llm_client.generate(prompt, system_prompt)