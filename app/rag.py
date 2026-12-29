import hashlib
from pathlib import Path
import numpy as np

SYSTEM = ("Answer only from the context. Cite the source file in square brackets, "
          "like [refunds.md]. If the context does not contain the answer, reply exactly: I don't know.")


class Corpus:
    def __init__(self, docs_dir: str, embed):
        self.chunks = []
        digest = hashlib.sha256()
        for path in sorted(Path(docs_dir).glob("*.md")):
            text = path.read_text(encoding="utf-8")
            digest.update(path.name.encode() + b"\0" + text.encode() + b"\0")
            self.chunks += [(path.name, p.strip()) for p in text.split("\n\n") if p.strip()]
        if not self.chunks:
            raise ValueError(f"No .md files with text in {docs_dir}")
        # Changes whenever any document changes, so old cache entries stop matching.
        self.version = digest.hexdigest()[:12]
        self.vectors = np.array([embed(c) for _, c in self.chunks])

    def retrieve(self, q_vec, k: int = 4):
        scores = self.vectors @ np.array(q_vec)
        top = np.argsort(scores)[::-1][:k]
        return [(*self.chunks[i], float(scores[i])) for i in top]
