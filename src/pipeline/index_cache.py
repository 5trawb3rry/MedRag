import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy

from src.vector_store.vector_store import EMBEDDING_DIMENSION


CACHE_VERSION = 1


class IndexCache:
    def __init__(self, cache_dir, chunk_size, overlap, model_name):
        self.cache_dir = Path(cache_dir)
        self.config = {
            "cache_version": CACHE_VERSION,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "model_name": model_name,
            "embedding_dimension": EMBEDDING_DIMENSION,
        }

    def fingerprint(self, documents):
        digest = hashlib.sha256()
        digest.update(
            json.dumps(self.config, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        )
        for document in documents:
            try:
                encoded_document = json.dumps(
                    document,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Documents must contain JSON-serializable values to use the index cache."
                ) from error
            digest.update(len(encoded_document).to_bytes(8, byteorder="big"))
            digest.update(encoded_document)
        return digest.hexdigest()

    def load(self, fingerprint):
        cache_path = self.cache_dir / fingerprint
        manifest_path = cache_path / "manifest.json"
        chunks_path = cache_path / "chunks.json"
        embeddings_path = cache_path / "embeddings.npy"
        if not all(path.is_file() for path in (manifest_path, chunks_path, embeddings_path)):
            return None

        try:
            with manifest_path.open("r", encoding="utf-8") as manifest_file:
                manifest = json.load(manifest_file)
            if manifest.get("fingerprint") != fingerprint:
                return None

            with chunks_path.open("r", encoding="utf-8") as chunks_file:
                chunks = json.load(chunks_file)
            embeddings = numpy.load(embeddings_path, allow_pickle=False)
        except (OSError, json.JSONDecodeError, ValueError) as error:
            raise RuntimeError(
                f"Index cache at {cache_path} is unreadable. Remove that cache "
                "directory and restart to rebuild it."
            ) from error

        if (
            not isinstance(chunks, list)
            or not all(isinstance(chunk, dict) for chunk in chunks)
            or not isinstance(embeddings, numpy.ndarray)
            or embeddings.shape != (len(chunks), EMBEDDING_DIMENSION)
            or not numpy.isfinite(embeddings).all()
        ):
            raise RuntimeError(
                f"Index cache at {cache_path} is invalid. Remove that cache "
                "directory and restart to rebuild it."
            )

        return chunks, embeddings

    def save(self, fingerprint, chunks, embeddings):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.cache_dir / fingerprint
        if cache_path.exists():
            if self.load(fingerprint) is None:
                raise RuntimeError(
                    f"Cannot replace incomplete index cache at {cache_path}."
                )
            return

        temporary_path = Path(
            tempfile.mkdtemp(prefix=".index-cache-", dir=self.cache_dir)
        )
        try:
            with (temporary_path / "chunks.json").open(
                "w",
                encoding="utf-8",
            ) as chunks_file:
                json.dump(chunks, chunks_file, ensure_ascii=False)
            with (temporary_path / "embeddings.npy").open("wb") as embeddings_file:
                numpy.save(embeddings_file, embeddings, allow_pickle=False)
            with (temporary_path / "manifest.json").open(
                "w",
                encoding="utf-8",
            ) as manifest_file:
                json.dump(
                    {"fingerprint": fingerprint, **self.config},
                    manifest_file,
                    sort_keys=True,
                )

            try:
                os.rename(temporary_path, cache_path)
            except FileExistsError:
                if self.load(fingerprint) is None:
                    raise RuntimeError(
                        f"Another process created an incomplete index cache at {cache_path}."
                    )
        finally:
            if temporary_path.exists():
                shutil.rmtree(temporary_path)
