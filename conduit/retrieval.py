"""Answering from your own documents, and knowing when they don't say.

Three decisions, each measured by evals/rag_eval.py on labelled questions:

  route     Is this a question about the documents, or a command? Similarity to
            the documents alone can't tell: the write-up is about the commands,
            so "open Spotify and play some music" sits closer to it than most
            real questions do. What separates them is the margin: similarity to
            the documents minus similarity to known command phrasings.
  retrieve  Which passages answer it. Dense search by default; BM25 and a
            reciprocal-rank-fused hybrid are kept for comparison, because on
            paraphrased questions BM25 added more noise than it found.
  abstain   Is the best passage close enough to answer from? If not, the agent
            says it doesn't know instead of letting the model fill the gap.

Both thresholds are fitted by the eval and stored in docs_gate.json. Without
that file nothing is routed here, because an uncalibrated router would take
commands away from the tools.

Nothing here imports a model or opens a connection at import time. The
embedder is passed in, so tests use a fake and the eval can compare modes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol

import numpy as np

from conduit import config

# ---------------------------------------------------------------- documents


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage and where it came from."""

    id: str  # "ENGINEERING.md:14"
    source: str  # file name
    heading: str  # "Knowing when it didn't hear you > Results"
    text: str

    @property
    def section(self) -> str:
        """The innermost heading, which is what a reader would cite."""
        return self.heading.split(" > ")[-1]

    def for_embedding(self) -> str:
        return f"{self.heading}\n{self.text}"


_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_BULLET = re.compile(r"^(?:[-*+]|\d+\.)\s")


def chunk_markdown(text: str, source: str, max_words: int = 120) -> list[Chunk]:
    """Split on headings, then pack paragraphs up to ``max_words``.

    Every chunk carries its heading path, so a passage about "the threshold"
    still says which threshold. Tables and code blocks are kept whole: half a
    table is worse than a long chunk.
    """
    chunks: list[Chunk] = []
    path: list[tuple[int, str]] = []
    paras: list[str] = []

    def flush() -> None:
        heading = " > ".join(h for _, h in path) or source
        buf: list[str] = []
        words = 0
        for para in paras:
            n = len(para.split())
            if buf and words + n > max_words:
                chunks.append(Chunk(f"{source}:{len(chunks)}", source, heading, "\n\n".join(buf)))
                buf, words = [], 0
            buf.append(para)
            words += n
        if buf:
            chunks.append(Chunk(f"{source}:{len(chunks)}", source, heading, "\n\n".join(buf)))
        paras.clear()

    block: list[str] = []
    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
            block.append(line)
            continue
        m = None if in_code else _HEADING.match(line)
        if m:
            if block:
                paras.append("\n".join(block).strip())
                block = []
            flush()
            level = len(m.group(1))
            path = [(lv, h) for lv, h in path if lv < level] + [(level, m.group(2))]
            continue
        if not line.strip() and not in_code:
            if block:
                paras.append("\n".join(block).strip())
                block = []
            continue
        if line.strip() in ("---", "***") and not in_code:
            continue
        if not in_code and _BULLET.match(line) and block:
            paras.append("\n".join(block).strip())  # each list item stands on its own
            block = []
        block.append(line)
    if block:
        paras.append("\n".join(block).strip())
    flush()
    return [c for c in chunks if len(c.text.split()) >= 5]  # drop link lists and stubs


def load_documents(folder: Path, patterns: Iterable[str] = ("*.md", "*.txt")) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pattern in patterns:
        for path in sorted(folder.rglob(pattern)):
            chunks.extend(chunk_markdown(path.read_text(errors="replace"), path.name))
    return chunks


# ---------------------------------------------------------------- lexical

_TOKEN = re.compile(r"[a-z0-9]+(?:[._'/-][a-z0-9]+)*")
_STOP = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "did", "do", "does", "for", "from",
    "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of",
    "on", "or", "so", "that", "the", "their", "then", "there", "these", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "will", "with", "you", "your"
})


def tokenize(text: str) -> list[str]:
    """Lowercase words, keeping version numbers and identifiers whole ("qwen2.5", "p50")."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    """Okapi BM25. Plain Python: a few hundred passages don't need an index server."""

    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(len(docs), 1)
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: Sequence[str]) -> list[float]:
        out = []
        for tf, length in zip(self.tf, self.len, strict=True):
            s = 0.0
            for t in query:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * length / self.avg))
            out.append(s)
        return out


# ---------------------------------------------------------------- dense


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        """Unit-length vectors, one row per text. ``kind`` is "query" or "document"."""
        ...


class OllamaEmbedder:
    """Embeddings from a local Ollama model. nomic-embed-text wants task prefixes."""

    PREFIX: ClassVar[dict[str, str]] = {"query": "search_query: ", "document": "search_document: "}

    def __init__(self, model: str = config.EMBED_MODEL, url: str = config.LLM_URL,
                 batch: int = 32) -> None:
        self.name, self.url, self.batch = model, url, batch

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            part = [self.PREFIX.get(kind, "") + t for t in texts[i:i + self.batch]]
            req = urllib.request.Request(
                f"{self.url}/api/embed",
                data=json.dumps({"model": self.name, "input": part}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                rows.extend(json.loads(r.read())["embeddings"])
        return normalize(np.asarray(rows, dtype=np.float32))


class CachedEmbedder:
    """Document vectors cached on disk by content hash, so restarts don't re-embed."""

    def __init__(self, inner: Embedder, path: Path = config.EMBED_CACHE) -> None:
        self.inner, self.path, self.name = inner, path, inner.name
        try:
            self._cache: dict[str, list[float]] = json.loads(path.read_text())
        except (OSError, ValueError):
            self._cache = {}

    def _key(self, text: str, kind: str) -> str:
        return hashlib.sha1(f"{self.name}\0{kind}\0{text}".encode()).hexdigest()

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        if kind != "document":
            return self.inner.embed(texts, kind)  # queries are new every time
        keys = [self._key(t, kind) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing:
            vecs = self.inner.embed([texts[i] for i in missing], kind)
            for i, v in zip(missing, vecs, strict=True):
                self._cache[keys[i]] = [round(float(x), 6) for x in v]
            self.path.write_text(json.dumps(self._cache))
        return normalize(np.asarray([self._cache[k] for k in keys], dtype=np.float32))


def normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


# ---------------------------------------------------------------- search


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # the fused score used for ranking
    similarity: float | None  # cosine to the query, if dense search ran


@dataclass
class Retriever:
    """BM25, dense or hybrid search over a fixed set of chunks."""

    chunks: list[Chunk]
    embedder: Embedder | None = None
    mode: str = "hybrid"  # "bm25" | "dense" | "hybrid"
    rrf_k: int = 60
    _bm25: BM25 = field(init=False, repr=False)
    _vectors: np.ndarray | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        if self.mode != "bm25" and self.embedder is None:
            raise ValueError(f"mode {self.mode!r} needs an embedder")
        self._bm25 = BM25([tokenize(c.for_embedding()) for c in self.chunks])
        if self.embedder is not None and self.chunks:
            self._vectors = self.embedder.embed([c.for_embedding() for c in self.chunks],
                                                "document")

    def search(self, query: str, k: int = 5, qvec: np.ndarray | None = None) -> list[Hit]:
        """The top ``k`` passages. ``qvec`` saves embedding a query twice."""
        if not self.chunks:
            return []
        lex = np.asarray(self._bm25.scores(tokenize(query)))
        sims: np.ndarray | None = None
        if self._vectors is not None and self.mode != "bm25":
            assert self.embedder is not None
            q = self.embedder.embed([query], "query")[0] if qvec is None else qvec
            sims = self._vectors @ q

        if self.mode == "bm25":
            fused = lex
        elif self.mode == "dense":
            assert sims is not None
            fused = sims
        else:
            assert sims is not None
            fused = rrf([ranks(lex), ranks(sims)], self.rrf_k)
        order = np.argsort(-fused, kind="stable")[:k]
        return [Hit(self.chunks[i], float(fused[i]),
                    None if sims is None else float(sims[i])) for i in order]


def ranks(scores: np.ndarray) -> np.ndarray:
    """1 for the best score, 2 for the next, and so on."""
    out = np.empty(len(scores), dtype=np.int64)
    out[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return out


def rrf(rankings: Sequence[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion: rank-based, so BM25 and cosine never share a scale."""
    return np.sum([1.0 / (k + r) for r in rankings], axis=0)


# ---------------------------------------------------------------- routing and abstention

# How commands are phrased: the tuned set of evals/eval_tools.py, small talk
# included. The held-out sets are never added here, so routing is measured on
# phrasings it has not seen.
COMMAND_EXAMPLES = (
    "open Spotify", "open Chrome", "launch Slack", "play the music", "pause", "next song",
    "skip this track", "go back to the previous song", "what's playing", "what song is this",
    "what's in my clipboard", "what did I just copy", "what files are in my downloads",
    "show me what's on my desktop", "what can you do", "hello",
    "trash the screenshots in my downloads", "empty the archives from my desktop",
)


@dataclass(frozen=True)
class DocsGate:
    """The two fitted thresholds. None means not calibrated."""

    route: float | None = None  # on the margin: docs similarity minus command similarity
    answer: float | None = None  # on the best passage's cosine similarity
    params: dict[str, Any] | None = None

    @classmethod
    def load(cls, path: Path | None = None, embed_model: str | None = None) -> DocsGate:
        try:
            params = json.loads(Path(path or config.DOCS_GATE_FILE).read_text())
        except (OSError, ValueError):
            return cls()
        if embed_model is not None and params.get("embed_model") != embed_model:
            return cls()  # fitted on another embedding space; its thresholds mean nothing here
        return cls(params.get("route"), params.get("answer"), params)


@dataclass(frozen=True)
class Found:
    """A question the router sent to the documents, and what search found."""

    hits: list[Hit]
    margin: float
    answerable: bool


class Docs:
    """Routes questions to the documents and finds the passages that answer them."""

    def __init__(self, retriever: Retriever, gate: DocsGate, k: int = 4) -> None:
        if retriever.embedder is None or retriever._vectors is None:
            raise ValueError("routing needs embedded documents")
        self.retriever, self.gate, self.k = retriever, gate, k
        self.embedder: Embedder = retriever.embedder
        self._commands = self.embedder.embed(list(COMMAND_EXAMPLES), "query")

    def margin(self, qvec: np.ndarray) -> float:
        assert self.retriever._vectors is not None
        return float((self.retriever._vectors @ qvec).max() - (self._commands @ qvec).max())

    def lookup(self, text: str) -> Found | None:
        """None if this isn't a question for the documents; the tools handle it."""
        if self.gate.route is None:
            return None
        qvec = self.embedder.embed([text], "query")[0]
        m = self.margin(qvec)
        if m < self.gate.route:
            return None
        hits = self.retriever.search(text, self.k, qvec)
        best = max((h.similarity for h in hits if h.similarity is not None), default=None)
        ok = bool(hits) and (self.gate.answer is None or best is None
                             or best >= self.gate.answer)
        return Found(hits, m, ok)


# ---------------------------------------------------------------- answering

NOT_FOUND = "I couldn't find that in your documents."
NO_ANSWER = "NOT_IN_DOCS"  # what the model is told to say when the passages don't answer

DOCS_SYSTEM = (f"Answer the question using only the numbered passages, in one or two short "
               f"sentences, and cite the passage you used like [1]. If the passages do not "
               f"contain the answer, reply exactly {NO_ANSWER}.")


def format_passages(hits: Sequence[Hit]) -> str:
    return "\n".join(f"[{i}] ({h.chunk.source} > {h.chunk.section}) {h.chunk.text}"
                     for i, h in enumerate(hits, 1))


def prompt(question: str, hits: Sequence[Hit]) -> list[dict[str, str]]:
    return [{"role": "system", "content": DOCS_SYSTEM},
            {"role": "user", "content": f"{format_passages(hits)}\n\nQuestion: {question}"}]


_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1] or [1, 3]


def grounded(answer: str, n_passages: int) -> bool:
    """True if the answer cites at least one passage and every citation exists."""
    if NO_ANSWER in answer:
        return False
    cited = [int(n) for group in _CITE.findall(answer) for n in group.split(",")]
    return bool(cited) and all(1 <= c <= n_passages for c in cited)


def open_index(folder: Path = config.DOCS_DIR,
               embedder: Embedder | None = None) -> tuple[Docs | None, str]:
    """Index a folder for questions. Returns the index, or None, and a line saying which."""
    chunks = load_documents(folder) if folder.is_dir() else []
    if not chunks:
        return None, f"docs:      nothing to search in {folder}"
    files = len({c.source for c in chunks})
    try:
        emb = embedder or CachedEmbedder(OllamaEmbedder())
        docs = Docs(Retriever(chunks, emb, "dense"), DocsGate.load(embed_model=emb.name))
    except (OSError, ValueError, KeyError) as e:
        return None, (f"docs:      off, {config.EMBED_MODEL} unavailable ({type(e).__name__}). "
                      f"ollama pull {config.EMBED_MODEL}")
    if docs.gate.route is None:
        return None, ("docs:      off, not calibrated for this embedder. "
                      "python evals/rag_eval.py --write")
    return docs, (f"docs:      {len(chunks)} passages from {files} file(s) via {emb.name}; "
                  f"routes at margin {docs.gate.route:+.3f}, answers above similarity "
                  f"{docs.gate.answer if docs.gate.answer is not None else 0:.3f}")
