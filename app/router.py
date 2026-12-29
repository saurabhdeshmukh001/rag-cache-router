import re

HARD_WORDS = re.compile(r"\b(compare|comparison|why|explain|difference|versus|vs|trade-?offs?|should)\b", re.I)


def classify(query: str, scores: list[float]) -> str:
    """Rule-based router. Measure it on data/router_labels.jsonl before trusting it."""
    if HARD_WORDS.search(query):
        return "complex"
    if len(query.split()) > 20 or query.count("?") > 1:
        return "complex"
    # Several near-equal chunks suggest the answer has to be combined from them.
    if len(scores) >= 3 and scores[0] < 0.5 and scores[0] - scores[2] < 0.03:
        return "complex"
    return "simple"
