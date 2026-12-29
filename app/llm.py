from functools import lru_cache
from . import config


@lru_cache(maxsize=1)
def _encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


def embed(text: str) -> list[float]:
    return _encoder().encode(text, normalize_embeddings=True).tolist()


def complete(model: str, system: str, user: str) -> dict:
    import litellm
    r = litellm.completion(model=model, max_tokens=800, messages=[
        {"role": "system", "content": system}, {"role": "user", "content": user}])
    return {"text": r.choices[0].message.content or "",
            "input_tokens": r.usage.prompt_tokens,
            "output_tokens": r.usage.completion_tokens}


def cost(model: str, input_tokens: int, output_tokens: int) -> float:
    inp, out = config.PRICES[model]
    return (input_tokens * inp + output_tokens * out) / 1_000_000
