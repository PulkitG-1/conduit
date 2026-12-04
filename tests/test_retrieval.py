"""Document search, with a fake embedder so nothing needs Ollama.

The fake maps words to concepts, so "rejected" and "overfit" can land near each
other the way a real embedding would put them, while BM25 still only sees the
words. That is enough to test what each half of hybrid search is for.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from conduit import retrieval as r
from conduit.text import for_ear

DOC = """# Notes

Intro line that is long enough to keep as a passage.

## Choosing the model

The smallest model was fastest but it had overfit to the prompt, so it was rejected.

## Latency

- A simple command answers in 875 ms at the median.
- The first version took 10,432 ms end to end.

## Tables

| change | effect |
|---|---|
| reasoning off | much faster |

```
code blocks stay whole even with # hashes inside
```

tiny
"""


class FakeEmbedder:
    """Bag of concepts. Words in the same group share a dimension; other words don't count."""

    GROUPS = (("overfit", "rejected", "picked", "chosen", "model", "smallest"),
              ("latency", "fast", "fastest", "slow", "ms", "median", "command", "took", "take"),
              ("table", "reasoning", "effect", "change"),
              ("open", "launch", "play", "pause", "song", "track", "spotify", "clipboard",
               "files", "downloads", "trash", "playing", "hello", "music"))

    def __init__(self) -> None:
        self.name = "fake-embed"
        self.calls: list[tuple[int, str]] = []
        self.dims = {w: i for i, g in enumerate(self.GROUPS) for w in g}

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        self.calls.append((len(texts), kind))
        out = np.zeros((len(texts), len(self.GROUPS)), dtype=np.float32)
        for row, text in enumerate(texts):
            for w in r.tokenize(text):
                if w in self.dims:
                    out[row, self.dims[w]] += 1
        return r.normalize(out)


@pytest.fixture
def chunks() -> list[r.Chunk]:
    return r.chunk_markdown(DOC, "notes.md")


class TestChunking:
    def test_each_passage_knows_its_heading_path(self, chunks) -> None:
        overfit = next(c for c in chunks if "overfit" in c.text)
        assert overfit.heading == "Notes > Choosing the model"
        assert overfit.section == "Choosing the model"
        assert overfit.for_embedding().startswith("Notes > Choosing the model\n")

    def test_a_long_list_splits_between_items_not_inside_one(self) -> None:
        latency = [c for c in r.chunk_markdown(DOC, "n.md", max_words=12)
                   if c.section == "Latency"]
        assert len(latency) == 2
        assert "875" in latency[0].text and "10,432" in latency[1].text

    def test_tables_and_code_stay_whole(self, chunks) -> None:
        assert any("| change | effect |" in c.text and "reasoning off" in c.text
                   for c in chunks)
        code = next(c for c in chunks if "code blocks" in c.text)
        assert "# hashes" in code.text and code.section == "Tables"

    def test_fragments_are_dropped(self) -> None:
        parts = r.chunk_markdown("# A\n\nSee also\n\n# B\n\nA real passage of several words.", "x")
        assert [c.section for c in parts] == ["B"]

    def test_long_sections_are_split(self) -> None:
        text = "# H\n\n" + "\n\n".join(" ".join(["word"] * 50) for _ in range(5))
        parts = r.chunk_markdown(text, "x.md", max_words=120)
        assert len(parts) > 1
        assert all(len(c.text.split()) <= 120 for c in parts)

    def test_ids_are_unique(self, chunks) -> None:
        assert len({c.id for c in chunks}) == len(chunks)

    def test_loads_markdown_and_text_from_a_folder(self, tmp_path: Path) -> None:
        (tmp_path / "a.md").write_text(DOC)
        (tmp_path / "b.txt").write_text("A plain text note with enough words to keep it.")
        (tmp_path / "c.pdf").write_bytes(b"%PDF not read")
        assert {c.source for c in r.load_documents(tmp_path)} == {"a.md", "b.txt"}


class TestLexical:
    def test_keeps_versions_and_identifiers_whole(self) -> None:
        assert r.tokenize("Why qwen2.5 and not p50?") == ["qwen2.5", "not", "p50"]

    def test_stopwords_dont_score(self) -> None:
        bm = r.BM25([["the", "cat"], ["dog"]])
        assert bm.scores(r.tokenize("the")) == [0.0, 0.0]

    def test_rare_terms_outweigh_common_ones(self) -> None:
        docs = [["model", "fast"], ["model", "slow"], ["model", "overfit"]]
        s = r.BM25(docs).scores(["model", "overfit"])
        assert int(np.argmax(s)) == 2


class TestFusion:
    def test_ranks(self) -> None:
        assert list(r.ranks(np.array([0.1, 0.9, 0.5]))) == [3, 1, 2]

    def test_rrf_rewards_agreement_over_one_strong_vote(self) -> None:
        a = np.array([1, 2, 3])
        b = np.array([3, 1, 2])
        fused = r.rrf([a, b], k=60)
        assert int(np.argmax(fused)) == 1  # 2nd and 1st beats 1st and 3rd


class TestRetriever:
    def test_bm25_finds_exact_numbers(self, chunks) -> None:
        hits = r.Retriever(chunks, mode="bm25").search("875", k=1)
        assert "875" in hits[0].chunk.text and hits[0].similarity is None

    def test_dense_finds_meaning_without_shared_words(self, chunks) -> None:
        q = "why was it rejected"
        lexical = r.Retriever(chunks, mode="bm25").search(q, k=1)[0]
        dense = r.Retriever(chunks, FakeEmbedder(), mode="dense").search(q, k=1)[0]
        assert "overfit" in dense.chunk.text
        assert dense.similarity is not None and dense.similarity > 0
        assert lexical.chunk.section == dense.chunk.section  # "rejected" appears too
        dense_only = r.Retriever(chunks, FakeEmbedder(), mode="dense")
        top = dense_only.search("which one got picked", 1)[0]  # no word in common
        assert "overfit" in top.chunk.text

    def test_hybrid_reports_similarity_for_the_gate(self, chunks) -> None:
        hits = r.Retriever(chunks, FakeEmbedder()).search("how long does a command take", k=3)
        assert len(hits) == 3
        assert all(h.similarity is not None for h in hits)
        assert hits[0].chunk.section == "Latency"

    def test_documents_are_embedded_once(self, chunks) -> None:
        emb = FakeEmbedder()
        ret = r.Retriever(chunks, emb)
        ret.search("a", 1)
        ret.search("b", 1)
        assert emb.calls == [(len(chunks), "document"), (1, "query"), (1, "query")]

    def test_dense_without_an_embedder_is_refused(self, chunks) -> None:
        with pytest.raises(ValueError):
            r.Retriever(chunks, mode="hybrid")

    def test_empty_index(self) -> None:
        assert r.Retriever([], mode="bm25").search("anything") == []


class TestCache:
    def test_documents_are_cached_on_disk_queries_are_not(self, chunks, tmp_path: Path) -> None:
        inner = FakeEmbedder()
        path = tmp_path / "cache.json"
        texts = [c.for_embedding() for c in chunks]
        first = r.CachedEmbedder(inner, path).embed(texts, "document")
        again = r.CachedEmbedder(inner, path).embed(texts, "document")  # a restart
        np.testing.assert_allclose(first, again, atol=1e-5)
        r.CachedEmbedder(inner, path).embed(["q"], "query")
        r.CachedEmbedder(inner, path).embed(["q"], "query")
        assert inner.calls == [(len(texts), "document"), (1, "query"), (1, "query")]

    def test_only_new_documents_are_embedded(self, tmp_path: Path) -> None:
        inner = FakeEmbedder()
        cache = r.CachedEmbedder(inner, tmp_path / "c.json")
        cache.embed(["one passage"], "document")
        cache.embed(["one passage", "a second passage"], "document")
        assert inner.calls == [(1, "document"), (1, "document")]

    def test_a_corrupt_cache_is_rebuilt(self, tmp_path: Path) -> None:
        path = tmp_path / "c.json"
        path.write_text("{not json")
        assert r.CachedEmbedder(FakeEmbedder(), path).embed(["x y"], "document").shape[0] == 1


class TestGate:
    def test_loads_thresholds_fitted_on_the_same_embedder(self, tmp_path: Path) -> None:
        path = tmp_path / "g.json"
        path.write_text('{"route": 0.05, "answer": 0.62, "embed_model": "fake-embed"}')
        gate = r.DocsGate.load(path, embed_model="fake-embed")
        assert (gate.route, gate.answer) == (0.05, 0.62)

    def test_ignores_thresholds_from_another_embedding_space(self, tmp_path: Path) -> None:
        path = tmp_path / "g.json"
        path.write_text('{"route": 0.05, "answer": 0.62, "embed_model": "other"}')
        assert r.DocsGate.load(path, embed_model="fake-embed") == r.DocsGate()

    def test_missing_file_means_uncalibrated(self, tmp_path: Path) -> None:
        assert r.DocsGate.load(tmp_path / "none.json").route is None


def docs(chunks, route: float | None = 0.0, answer: float | None = None) -> r.Docs:
    return r.Docs(r.Retriever(chunks, FakeEmbedder(), "dense"), r.DocsGate(route, answer))


class TestRouting:
    """Commands stay with the tools; questions about the documents don't."""

    def test_a_question_about_the_documents_is_routed_here(self, chunks) -> None:
        found = docs(chunks).lookup("why was the smallest model rejected")
        assert found is not None and found.answerable and found.margin > 0
        assert "overfit" in found.hits[0].chunk.text

    @pytest.mark.parametrize("command", ["open Spotify", "pause the music", "hello"])
    def test_commands_go_to_the_tools(self, chunks, command: str) -> None:
        assert docs(chunks).lookup(command) is None

    def test_uncalibrated_routes_nothing(self, chunks) -> None:
        assert docs(chunks, route=None).lookup("why was the smallest model rejected") is None

    def test_routed_but_not_close_enough_is_unanswerable(self, chunks) -> None:
        found = docs(chunks, answer=0.999).lookup("why was the model rejected after latency")
        assert found is not None and not found.answerable

    def test_the_question_is_embedded_once(self, chunks) -> None:
        d = docs(chunks)
        d.embedder.calls.clear()  # type: ignore[attr-defined]
        d.lookup("why was the smallest model rejected")
        assert d.embedder.calls == [(1, "query")]  # type: ignore[attr-defined]

    def test_needs_embedded_documents(self, chunks) -> None:
        with pytest.raises(ValueError):
            r.Docs(r.Retriever(chunks, mode="bm25"), r.DocsGate(0.0))

    def test_command_examples_are_the_tuned_set_only(self) -> None:
        assert "fire up Safari" not in r.COMMAND_EXAMPLES  # held-out stays held out
        assert len(set(r.COMMAND_EXAMPLES)) == len(r.COMMAND_EXAMPLES)


class TestGrounding:
    @pytest.mark.parametrize(("answer", "n", "ok"), [
        ("It overfit [1].", 3, True),
        ("It overfit [1, 3].", 3, True),
        ("It overfit [1][2].", 2, True),
        ("It overfit.", 3, False),  # uncited: could be the model's own knowledge
        ("It overfit [4].", 3, False),  # cites a passage it was never given
        ("It overfit [0].", 3, False),
        ("NOT_IN_DOCS", 3, False),
        ("Not in docs. NOT_IN_DOCS [1]", 3, False),
    ])
    def test_grounded(self, answer: str, n: int, ok: bool) -> None:
        assert r.grounded(answer, n) is ok

    def test_citations_are_not_read_aloud(self) -> None:
        assert for_ear("It had overfit [1], so it went [2, 3].") == "It had overfit, so it went."


class TestPrompt:
    def test_passages_are_numbered_with_their_source(self, chunks) -> None:
        hits = r.Retriever(chunks, mode="bm25").search("875 ms", k=2)
        msgs = r.prompt("how fast", hits)
        assert r.NO_ANSWER in msgs[0]["content"]
        assert msgs[1]["content"].startswith("[1] (notes.md > Latency)")
        assert msgs[1]["content"].endswith("Question: how fast")


class TestOpenIndex:
    def test_empty_folder(self, tmp_path: Path) -> None:
        index, line = r.open_index(tmp_path, FakeEmbedder())
        assert index is None and "nothing to search" in line

    def test_off_until_calibrated(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(r.config, "DOCS_GATE_FILE", tmp_path / "missing.json")
        (tmp_path / "n.md").write_text(DOC)
        index, line = r.open_index(tmp_path, FakeEmbedder())
        assert index is None and "not calibrated" in line

    def test_on_when_calibrated(self, tmp_path: Path, monkeypatch) -> None:
        gate = tmp_path / "g.json"
        gate.write_text('{"route": 0.0, "answer": 0.1, "embed_model": "fake-embed"}')
        monkeypatch.setattr(r.config, "DOCS_GATE_FILE", gate)
        (tmp_path / "n.md").write_text(DOC)
        index, line = r.open_index(tmp_path, FakeEmbedder())
        assert index is not None and "fake-embed" in line

    def test_off_when_embedding_fails(self, tmp_path: Path) -> None:
        class Down(FakeEmbedder):
            def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
                raise OSError("connection refused")

        (tmp_path / "n.md").write_text(DOC)
        index, line = r.open_index(tmp_path, Down())
        assert index is None and "unavailable" in line
