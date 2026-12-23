"""Persistent LlamaIndex vector index with a deterministic local embedding."""
from pathlib import Path
import hashlib
import json
import math
import re

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import TextNode

from .extract import extract_pdf


class HashEmbedding(BaseEmbedding):
    """Signed token hashing for an offline baseline; not a semantic model."""
    dimensions: int = 384

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in re.findall(r"\w+", text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "little") % self.dimensions
            vector[slot] += 1 if digest[4] & 1 else -1
        norm = math.sqrt(sum(x*x for x in vector)) or 1
        return [x / norm for x in vector]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)


def build_index(paths: list[Path], directory: Path, captioner=None):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "index_store.json").exists():
        raise ValueError("Index already exists. Choose a new directory.")
    records = []
    for path in paths:
        records.extend(extract_pdf(path, directory / "images", captioner))
    if not records:
        raise ValueError("No PDF pages found")
    nodes = []
    for i, record in enumerate(records):
        metadata = {k: v for k, v in record.items() if k != "text"}
        nodes.append(TextNode(id_=f"evidence-{i}", text=record["text"], metadata=metadata,
                              excluded_embed_metadata_keys=list(metadata)))
    index = VectorStoreIndex(nodes, embed_model=HashEmbedding())
    index.storage_context.persist(persist_dir=str(directory))
    (directory / "manifest.json").write_text(json.dumps({"version": 1, "records": len(nodes)}), encoding="utf-8")
    return index


def load_index(directory: Path):
    context = StorageContext.from_defaults(persist_dir=str(directory))
    return load_index_from_storage(context, embed_model=HashEmbedding())


def retrieve(index, question: str, top_k: int = 5) -> list[dict]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    hits = index.as_retriever(similarity_top_k=top_k).retrieve(question)
    return [{"text": hit.node.text, **hit.node.metadata, "score": float(hit.score or 0)}
            for hit in hits]
