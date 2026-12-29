"""python evaluate.py sweep | router | compare"""
import json
import re
import sys
import tempfile

import numpy as np
import pandas as pd

from app import cache, config, llm, router
from app.pipeline import Pipeline


def load(name):
    with open(f"data/{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sweep():
    pairs = load("pairs")
    scored = []
    for p in pairs:
        a, b = llm.embed(cache.normalize(p["a"])), llm.embed(cache.normalize(p["b"]))
        guard = cache.numbers(p["a"]) == cache.numbers(p["b"])
        scored.append((float(np.dot(a, b)), guard, p["same"]))
    print("threshold  hit_rate_on_paraphrases  false_hits")
    for t in np.arange(0.70, 0.991, 0.01):
        hits = sum(s >= t and g for s, g, same in scored if same)
        false = sum(s >= t and g for s, g, same in scored if not same)
        print(f"{t:9.2f}  {hits / max(1, sum(x[2] for x in scored)):23.0%}  {false:10d}")
    print("Pick the lowest threshold with 0 false hits. If its hit rate is near 0, "
          "embeddings alone cannot separate your pairs.")


def route_accuracy():
    rows = load("router_labels")
    wrong = [r for r in rows if router.classify(r["query"], []) != r["label"]]
    print(f"accuracy {1 - len(wrong) / len(rows):.0%} on {len(rows)} queries")
    for r in wrong:
        print("  wrong:", r["query"], "->", r["label"])


def judge(question, reference, answer):
    r = llm.complete(config.LARGE_MODEL,
                     "Grade the answer against the reference. Reply with one digit: 1 if correct, 0 if not.",
                     f"Question: {question}\nReference: {reference}\nAnswer: {answer}")
    m = re.search(r"[01]", r["text"])
    return int(m.group()) if m else None


def compare():
    items = load("eval")
    traffic = [(q, it["reference"]) for it in items for q in [it["question"], *it.get("paraphrases", [])]]
    order = np.random.default_rng(0).permutation(len(traffic))
    systems = {"baseline": (False, False), "cache": (True, False),
               "router": (False, True), "both": (True, True)}
    run_id = pd.Timestamp.now().strftime("%m%d-%H%M%S")
    with tempfile.TemporaryDirectory() as tmp:
        p = Pipeline(qdrant_path=None)
        for name, (use_cache, use_router) in systems.items():
            p.cache = cache.SemanticCache(p.corpus.vectors.shape[1])  # fresh cache per system
            run = f"{run_id}-{name}"
            for i in order:
                q, ref = traffic[i]
                out = p.answer(q, use_cache=use_cache, use_router=use_router, run=run)
                score = judge(q, ref, out["answer"])
                p.log.set_quality(out["log_id"], score)
        df = pd.read_sql("select * from requests where run like ?", p.log.db, params=(run_id + "%",))
    print(df.groupby("run").agg(
        requests=("id", "size"), cost_per_request=("cost", "mean"), hit_rate=("cache_hit", "mean"),
        p50_ms=("latency_ms", "median"), p95_ms=("latency_ms", lambda s: s.quantile(0.95)),
        quality=("quality", "mean")).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"sweep": sweep, "router": route_accuracy, "compare": compare}
    if command not in actions:
        sys.exit(__doc__)
    actions[command]()
