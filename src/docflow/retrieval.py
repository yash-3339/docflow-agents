"""Small dependency-free TF-IDF retriever over policy markdown files."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOP = set(
    "a an and are as at be by can do does for from has have how i if in is it its may me my "
    "of on or our should that the their there this to up was we what when which who will with "
    "you your must not no any per than then they them".split()
)


def _stem(t: str) -> str:
    """Tiny suffix stripper so 'meals' matches 'meal' and 'reimbursed' matches 'reimburse'."""
    for suf in ("ement", "ments", "ment", "ing", "ed", "es", "al", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            t = t[: -len(suf)]
            break
    # normalise a trailing 'e' so approve/approves/approved all collapse to 'approv'
    return t[:-1] if t.endswith("e") and len(t) > 4 else t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


def coverage(query: str, chunk_text: str) -> float:
    """Share of the query's content words that appear in the chunk (0..1)."""
    q = set(tokenize(query))
    return len(q & set(tokenize(chunk_text))) / len(q) if q else 0.0


@dataclass
class Chunk:
    source: str
    index: int
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._tfs = [Counter(tokenize(c.text)) for c in chunks]
        df: Counter = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self._norms = [self._norm(tf) for tf in self._tfs]

    def _norm(self, tf: Counter) -> float:
        return math.sqrt(sum((c * self._idf.get(t, 0)) ** 2 for t, c in tf.items())) or 1.0

    @classmethod
    def from_dir(cls, path: str | Path) -> "Retriever":
        chunks: list[Chunk] = []
        for f in sorted(Path(path).glob("*.md")):
            paras = [p.strip() for p in re.split(r"\n\s*\n", f.read_text(encoding="utf-8")) if p.strip()]
            for i, p in enumerate(paras):
                if not p.startswith("#"):  # headings are not answers on their own
                    chunks.append(Chunk(f.name, i, p))
        return cls(chunks)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = Counter(tokenize(query))
        qn = math.sqrt(sum((c * self._idf.get(t, 0)) ** 2 for t, c in q.items())) or 1.0
        hits = []
        for chunk, tf, norm in zip(self.chunks, self._tfs, self._norms):
            dot = sum(c * self._idf.get(t, 0) * tf[t] * self._idf.get(t, 0) for t, c in q.items() if t in tf)
            hits.append(Hit(chunk, dot / (qn * norm)))
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]
