import re
import time
import uuid
from qdrant_client import QdrantClient, models as m

from . import config


def normalize(q: str) -> str:
    q = q.lower()
    # Drop punctuation but keep it inside tokens like 2.5, c++, c#.
    q = re.sub(r"[^\w\s.+#-]|(?<!\w)[.-]|\.(?!\w)", " ", q)
    return " ".join(q.split())


def numbers(q: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:\.\d+)?", q))


class SemanticCache:
    def __init__(self, dim: int, path: str | None = None):
        self.client = QdrantClient(path=path) if path else QdrantClient(":memory:")
        if not self.client.collection_exists("cache"):
            self.client.create_collection(
                "cache", vectors_config=m.VectorParams(size=dim, distance=m.Distance.COSINE))

    def lookup(self, q_vec, query: str, version: str, tenant: str, threshold: float):
        # Filter before ranking, so a stale or foreign entry cannot hide a valid one.
        flt = m.Filter(must=[
            m.FieldCondition(key="version", match=m.MatchValue(value=version)),
            m.FieldCondition(key="tenant", match=m.MatchValue(value=tenant)),
            m.FieldCondition(key="created", range=m.Range(gte=time.time() - config.CACHE_TTL_S)),
        ])
        for p in self.client.query_points("cache", query=q_vec, query_filter=flt, limit=5).points:
            if p.score >= threshold and p.payload["numbers"] == numbers(query):
                return p.payload, p.score
        return None, None

    def store(self, q_vec, query: str, answer: str, sources: list, version: str, tenant: str):
        self.client.upsert("cache", points=[m.PointStruct(
            id=str(uuid.uuid4()), vector=q_vec,
            payload={"query": query, "answer": answer, "sources": sources, "version": version,
                     "tenant": tenant, "created": time.time(), "numbers": numbers(query)})])
