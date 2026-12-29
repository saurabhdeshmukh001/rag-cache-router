# Semantic caching and cost-aware routing for RAG

## Run
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q                        # offline, uses fake models
    export ANTHROPIC_API_KEY=...     # needed for real calls; costs money
    python evaluate.py sweep         # 1. tune THRESHOLD (downloads the embedding model)
    python evaluate.py router        # 2. check routing rules
    python evaluate.py compare       # 3. baseline vs cache vs router vs both
    streamlit run dashboard.py
    uvicorn app.api:app              # POST /ask {"query": "..."}

Set THRESHOLD with `export THRESHOLD=0.9`. Stop the API before running `compare`.

## Before you quote any numbers
The data files are tiny samples. Grow them to:
- data/pairs.jsonl: 50 paraphrase pairs and 50 near-miss pairs
- data/router_labels.jsonl: 100 hand-labelled queries
- data/eval.jsonl: your real question set, with paraphrases to simulate repeat traffic

Replace docs/*.md with your own documents, split into paragraphs by blank lines.
Restart after editing documents; the corpus version changes and old cache entries stop matching.
Spot-check the LLM judge's grades by hand. Latency in `compare` excludes the judge call.

## Not built yet
LLM-based router (compare it with the rules), authentication, a persistent document index.
