import threading
import time

from . import cache as cache_mod, config, llm, rag, router
from .logdb import Log


class Pipeline:
    def __init__(self, embed=llm.embed, complete=llm.complete, docs_dir=config.DOCS_DIR,
                 db_path=config.DB_PATH, qdrant_path=config.QDRANT_PATH):
        self.embed, self.complete = embed, complete
        self.corpus = rag.Corpus(docs_dir, embed)
        self.cache = cache_mod.SemanticCache(self.corpus.vectors.shape[1], qdrant_path)
        self.log = Log(db_path)
        self.lock = threading.Lock()  # local Qdrant and SQLite are shared by API threads

    def answer(self, query: str, tenant: str = "public", personal: bool = False,
               use_cache: bool = True, use_router: bool = True, run: str = "live") -> dict:
        with self.lock:
            return self._answer(query, tenant, personal, use_cache, use_router, run)

    def _answer(self, query, tenant, personal, use_cache, use_router, run):
        start = time.perf_counter()
        row = dict(run=run, query=query, cache_hit=0, escalated=0,
                   input_tokens=0, output_tokens=0, cost=0.0)
        use_cache = use_cache and not personal  # personal answers are never cached
        try:
            q_vec = self.embed(cache_mod.normalize(query))
            if use_cache:
                hit, _ = self.cache.lookup(q_vec, query, self.corpus.version, tenant, config.THRESHOLD)
                if hit:
                    row.update(cache_hit=1, route="cache")
                    return self._finish(row, start, hit["answer"], hit["sources"])

            chunks = self.corpus.retrieve(self.embed(query))
            scores = [s for *_, s in chunks]
            sources = sorted({name for name, _, _ in chunks})
            context = "\n\n".join(f"[{name}] {text}" for name, text, _ in chunks)
            prompt = f"Context:\n{context}\n\nQuestion: {query}"

            route = router.classify(query, scores) if use_router else "complex"
            model = config.SMALL_MODEL if route == "simple" else config.LARGE_MODEL
            text = self._call(model, prompt, row)
            if route == "simple" and self._weak(text, scores):
                row["escalated"] = 1
                model = config.LARGE_MODEL
                text = self._call(model, prompt, row)  # cost of both calls is counted
            row.update(route=route, model=model)

            if use_cache and text.strip() and "i don't know" not in text.lower():
                self.cache.store(q_vec, query, text, sources, self.corpus.version, tenant)
            return self._finish(row, start, text, sources)
        except Exception as e:
            row.update(error=repr(e), latency_ms=(time.perf_counter() - start) * 1000)
            self.log.add(**row)
            raise

    def _call(self, model, prompt, row):
        r = self.complete(model, rag.SYSTEM, prompt)
        row["input_tokens"] += r["input_tokens"]
        row["output_tokens"] += r["output_tokens"]
        row["cost"] += llm.cost(model, r["input_tokens"], r["output_tokens"])
        return r["text"]

    @staticmethod
    def _weak(text, scores):
        return ("i don't know" in text.lower() or "[" not in text
                or max(scores) < config.MIN_RETRIEVAL_SCORE)

    def _finish(self, row, start, text, sources):
        row["latency_ms"] = (time.perf_counter() - start) * 1000
        row_id = self.log.add(**row)
        return {"answer": text, "sources": sources, "cache_hit": bool(row["cache_hit"]),
                "route": row["route"], "log_id": row_id}
