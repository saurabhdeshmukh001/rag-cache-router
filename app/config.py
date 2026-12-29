import os

SMALL_MODEL = os.getenv("SMALL_MODEL", "anthropic/claude-haiku-5-5")
LARGE_MODEL = os.getenv("LARGE_MODEL", "anthropic/claude-sonnet-5-6")

# USD per 1M tokens: (input, output). Checked Dec 2026; re-check before reporting numbers.
# The Haiku price applies to prompts up to 100K tokens.
PRICES = {
    SMALL_MODEL: (0.10, 0.50),
    LARGE_MODEL: (2.00, 10.00),
}

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
THRESHOLD = float(os.getenv("THRESHOLD", "0.92"))   # placeholder: tune with evaluate.py sweep
CACHE_TTL_S = 7 * 24 * 3600
MIN_RETRIEVAL_SCORE = 0.30                          # below this, escalate
DB_PATH = os.getenv("DB_PATH", "requests.db")
QDRANT_PATH = os.getenv("QDRANT_PATH", ".qdrant")
DOCS_DIR = os.getenv("DOCS_DIR", "docs")
