"""Questions about your documents: are they routed, found, and refused when they should be?

    python evals/rag_eval.py            # retrieval, routing and abstention
    python evals/rag_eval.py --write    # also store both thresholds in docs_gate.json
    python evals/rag_eval.py --answer   # also drive the real agent and model end to end

Four questions, in the order they can fail:

  1. retrieval   Is a passage that answers the question in the top k? A passage
                 counts if it sits under a section the question names AND
                 contains one of its answer strings. Compared for bm25, dense
                 and a reciprocal-rank-fused hybrid.
  2. routing     Does a question about the documents go to the documents, and
                 does a command stay with the tools? The router's examples are
                 the tuned command set, so tuned commands are scored with
                 themselves left out, and held-out commands are reported apart.
  3. abstention  For questions the documents can't answer, is the best passage
                 measurably less similar than for ones they can?
  4. answers     (--answer) The real agent and model, tools faked. Correct and
                 cited for answerable questions, no cited answer for the rest,
                 and no command taken away from the tools.

Every threshold is reported leave-one-out: each question is judged by a
threshold chosen without it.

The questions were written by someone who had read the document. They were
paraphrased to share fewer words with it, which is what a real user does
without trying, but they are still one person's phrasings.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import argparse
import itertools
import json
import logging
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from cases import ADVERSARIAL, COMPOUND, HELDOUT, TUNED

from conduit import config, retrieval, tools

QUESTIONS = Path("evalset/docs_questions.jsonl")
# The notes as they were when the questions were written. docs/ keeps growing,
# and a question that was unanswerable becomes answerable the day the notes say it.
CORPUS = Path("evalset/docs_corpus")
KS = (1, 3, 5)
MAX_FALSE_REFUSE = 0.05  # abstaining on a real question costs most; the model is a second layer

# Asking for the documents in so many words. These must route.
DOC_ASKS = [
    "why did I stop using the qwen3 model",
    "what did I write about the confidence gate",
    "according to my notes how fast is a simple command",
    "look up in my docs why file names aren't spoken",
    "what does my write-up say went wrong with the calendar",
]
# Commands that share words with the documents or with "docs". These must not.
TRAPS = ["what files are in my documents", "open my notes", "show me the notes app"]


def load_questions(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def relevant(chunks, q):
    """Indices of passages that answer q: right section, and the answer is in it."""
    want = set(q["sections"])
    answers = [a.lower() for a in q["answer"]]
    return {i for i, c in enumerate(chunks)
            if c.section in want and any(a in c.text.lower() for a in answers)}


def wilson(k, n, z=1.96):
    if not n:
        return "n/a"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return f"{max(c - h, 0):.0%}-{min(c + h, 1):.0%}"


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def candidates(pos, neg):
    s = sorted(set(pos + neg))
    return [(a + b) / 2 for a, b in itertools.pairwise(s)] or s


def fewest_errors(pos, neg):
    """Threshold with the fewest misroutes, in the middle of the tied range."""
    cands = candidates(pos, neg)
    errs = [sum(p < t for p in pos) + sum(n >= t for n in neg) for t in cands]
    best = [t for t, e in zip(cands, errs, strict=True) if e == min(errs)]
    return (best[0] + best[-1]) / 2


def capped_refusals(pos, neg, budget=MAX_FALSE_REFUSE):
    """Highest threshold that refuses at most ``budget`` of the answerable questions."""
    allowed = int(budget * len(pos))
    ok = [t for t in candidates(pos, neg) if sum(p < t for p in pos) <= allowed]
    return max(ok) if ok else min(pos) - 1e-6


def loo(pos, neg, rule):
    """(positives below, negatives at or above), each judged by a threshold fitted without it."""
    below = sum(p < rule(pos[:i] + pos[i + 1:], neg) for i, p in enumerate(pos))
    above = sum(n >= rule(pos, neg[:i] + neg[i + 1:]) for i, n in enumerate(neg))
    return below, above


# ---------------------------------------------------------------- 1. retrieval

def retrieval_table(chunks, answerable, retrievers):
    rel = [relevant(chunks, q) for q in answerable]
    print(f"\n1. retrieval: {len(answerable)} answerable questions, {len(chunks)} passages")
    head = "  ".join(f"recall@{k:<2}" for k in KS)
    print(f"  {'mode':8} {head}   MRR@10   recall@3 95% CI")
    found3 = {}
    for mode, ret in retrievers.items():
        found = {k: 0 for k in KS}
        rr, found3[mode] = [], []
        for q, good in zip(answerable, rel, strict=True):
            ids = [chunks.index(h.chunk) for h in ret.search(q["q"], k=10)]
            first = next((r for r, i in enumerate(ids, 1) if i in good), None)
            rr.append(1 / first if first else 0.0)
            for k in KS:
                found[k] += first is not None and first <= k
            found3[mode].append(first is not None and first <= 3)
        n = len(answerable)
        print(f"  {mode:8} " + "  ".join(f"{found[k] / n:9.0%}" for k in KS)
              + f"   {statistics.mean(rr):6.3f}   {wilson(found[3], n)}")
    if "dense" in found3 and "hybrid" in found3:
        only_d = sum(d and not h for d, h in zip(found3["dense"], found3["hybrid"], strict=True))
        only_h = sum(h and not d for d, h in zip(found3["dense"], found3["hybrid"], strict=True))
        print(f"  paired, recall@3: dense alone finds {only_d} that hybrid misses, "
              f"hybrid alone finds {only_h}")
    for q, hit in zip(answerable, found3.get("dense", []), strict=False):
        if not hit:
            print(f"   dense miss@3: {q['q']!r}")


# ---------------------------------------------------------------- 2. routing

def routing(docs, vec, doc_qs, unanswerable):
    commands = list(retrieval.COMMAND_EXAMPLES)

    def margin(text):
        m = docs.margin(vec[text])
        if text in commands:  # score a tuned phrasing without itself as an example
            others = np.delete(docs._commands, commands.index(text), axis=0)
            m = float((docs.retriever._vectors @ vec[text]).max() - (others @ vec[text]).max())
        return m

    tuned = commands
    held = list(dict.fromkeys([t for t, _, _ in HELDOUT] + [t for t, _ in COMPOUND] + TRAPS))
    pos = [margin(t) for t in doc_qs]
    neg_t = [margin(t) for t in tuned]
    neg_h = [margin(t) for t in held]
    neg = neg_t + neg_h

    print(f"\n2. routing: margin = similarity to the documents minus similarity to the "
          f"{len(commands)} command examples")
    print(f"  doc questions  min {min(pos):+.3f}  median {statistics.median(pos):+.3f}")
    print(f"  commands       max {max(neg):+.3f}  median {statistics.median(neg):+.3f}  "
          f"(held-out max {max(neg_h):+.3f})")
    print(f"  AUC {auc(pos, neg):.3f}   held-out commands only {auc(pos, neg_h):.3f}")

    t = fewest_errors(pos, neg)
    to_tools, to_docs = loo(pos, neg, fewest_errors)
    held_to_docs = sum(n >= fewest_errors(pos, neg[:i] + neg[i + 1:])
                       for i, n in enumerate(neg) if i >= len(neg_t))
    print("  rule: fewest misroutes, threshold in the middle of the tied range")
    print(f"  leave-one-out: doc questions sent to the tools {to_tools}/{len(pos)} "
          f"({wilson(to_tools, len(pos))})")
    print(f"                 held-out commands sent to the docs {held_to_docs}/{len(neg_h)} "
          f"({wilson(held_to_docs, len(neg_h))}), tuned (scored without themselves) "
          f"{to_docs - held_to_docs}/{len(neg_t)}")
    print(f"  threshold fitted on all: {t:+.3f}")
    for name, texts in (("doc question", doc_qs), ("command", tuned + held)):
        for x in texts:
            wrong = margin(x) < t if name == "doc question" else margin(x) >= t
            if wrong:
                note = ", tuned: scored without itself, live it is an example" if x in tuned else ""
                print(f"   misrouted {name}: {x!r} ({margin(x):+.3f}{note})")
    print("  not labelled, shown for where they go:")
    for label, texts in (("adversarial", [x for x, _, _ in ADVERSARIAL]),
                         ("unanswerable", [q["q"] for q in unanswerable])):
        docs_side = [x for x in texts if margin(x) >= t]
        print(f"   {label}: {len(docs_side)}/{len(texts)} to the docs "
              f"{[x[:40] for x in docs_side]}")
    return t, {"auc": round(auc(pos, neg), 4), "loo_docs_to_tools": f"{to_tools}/{len(pos)}",
               "loo_heldout_commands_to_docs": f"{held_to_docs}/{len(neg_h)}"}


# ---------------------------------------------------------------- 3. abstention

def abstention(docs, vec, answerable, unanswerable):
    def best(q):
        return float((docs.retriever._vectors @ vec[q["q"]]).max())

    pos = [best(q) for q in answerable]
    neg = [best(q) for q in unanswerable]
    a = auc(pos, neg)
    print(f"\n3. abstention: best-passage similarity, {len(pos)} answerable vs "
          f"{len(neg)} unanswerable")
    print(f"  answerable    min {min(pos):.3f}  median {statistics.median(pos):.3f}")
    print(f"  unanswerable  max {max(neg):.3f}  median {statistics.median(neg):.3f}")
    print(f"  AUC {a:.3f}")
    refused, passed = loo(pos, neg, capped_refusals)
    t = capped_refusals(pos, neg)
    print(f"  rule: highest threshold refusing at most {MAX_FALSE_REFUSE:.0%} of answerable")
    print(f"  leave-one-out: refused {refused}/{len(pos)} answerable "
          f"({wilson(refused, len(pos))}), let through {passed}/{len(neg)} unanswerable "
          f"({wilson(passed, len(neg))})")
    print(f"  threshold fitted on all: {t:.3f}")
    print("  a let-through still has to survive the model (NOT_IN_DOCS) and the citation check")
    return t, {"auc": round(a, 4), "loo_false_refuse": f"{refused}/{len(pos)}",
               "loo_false_accept": f"{passed}/{len(neg)}"}


# ---------------------------------------------------------------- 4. end to end

FAKE = {"open_app": lambda a: f"opened {a.get('name')}",
        "playback": lambda a: f"spotify {a.get('action')}",
        "now_playing": lambda a: "Blinding Lights by The Weeknd",
        "list_files": lambda a: f"3 items in {a.get('folder')}. Newest is notes.pdf",
        "get_clipboard": lambda a: "meeting moved to 4pm"}


class Raw(logging.Handler):
    """Keeps what the model said before the citation check, for the misses."""

    def __init__(self):
        super().__init__()
        self.last = None

    def emit(self, record):
        if record.getMessage().startswith("docs answer"):
            self.last = record.args[0] if record.args else None


def end_to_end(docs, answerable, unanswerable, verbose):
    from openai import OpenAI

    from conduit.agent import Agent

    llm = OpenAI(base_url=f"{config.LLM_URL}/v1", api_key="ollama")
    raw = Raw()
    logging.getLogger("conduit").addHandler(raw)
    logging.getLogger("conduit").setLevel(logging.INFO)

    def run(name, args):
        return FAKE.get(name, lambda a: tools.fail("unknown_tool", name))(args)

    def no_preview(name, args):
        return tools.fail("no_preview", "not in this eval")

    llm.chat.completions.create(model=config.LLM_MODEL, max_tokens=1,
                                messages=[{"role": "user", "content": "hi"}])
    print(f"\n4. end to end: {config.LLM_MODEL}, real router and model, tools faked")

    def ask(text):
        raw.last = None
        t = time.perf_counter()
        r = Agent(llm, run=run, preview=no_preview, docs=docs).respond(text, 0.99)
        return r, (time.perf_counter() - t) * 1000, raw.last

    rows = []
    for q in answerable:
        r, ms, said = ask(q["q"])
        ok = r.path == "docs" and any(a.lower() in r.text.lower() for a in q["answer"])
        why = ("ok" if ok else "sent to the tools" if not r.path.startswith("docs") else
               "gate refused" if not r.llm_ms else
               "model abstained" if said and retrieval.NO_ANSWER in said else
               "uncited" if r.path == "docs_abstain" else "wrong answer")
        rows.append(("answerable", q["q"], r, ms, ok, why, said))
    for q in unanswerable:
        r, ms, said = ask(q["q"])
        why = ("gate refused" if r.path == "docs_abstain" and not r.llm_ms else
               "model or citation check" if r.path == "docs_abstain" else
               "cited an answer" if r.path == "docs" else "left to the tools")
        rows.append(("unanswerable", q["q"], r, ms, r.path != "docs", why, said))
    cmds = list(dict.fromkeys([t for t, _, _ in HELDOUT] + [t for t, _ in COMPOUND] + TRAPS))
    for text in cmds:
        r, ms, said = ask(text)
        ok = not r.path.startswith("docs")
        rows.append(("command", text, r, ms, ok, "ok" if ok else "taken by the docs", said))

    def tally(kind):
        sel = [x for x in rows if x[0] == kind]
        k = sum(x[4] for x in sel)
        reasons = {}
        for x in sel:
            reasons[x[5]] = reasons.get(x[5], 0) + 1
        return k, len(sel), ", ".join(f"{a}: {b}" for a, b in sorted(reasons.items()))

    k, n, why = tally("answerable")
    print(f"  answerable    correct and cited {k}/{n} ({wilson(k, n)})   [{why}]")
    k, n, why = tally("unanswerable")
    print(f"  unanswerable  no cited answer   {k}/{n}   [{why}]")
    k, n, why = tally("command")
    print(f"  commands      kept by the tools {k}/{n}")
    ms = [x[3] for x in rows if x[2].path == "docs"]
    if ms:
        print(f"  document answer latency p50 {statistics.median(ms):.0f}ms "
              f"(one embedding, one model call)")

    for kind, text, r, _, ok, why, said in rows:
        if verbose or not ok:
            print(f"   {'ok  ' if ok else 'MISS'} [{kind}, {why}] {text!r}\n"
                  f"        -> [{r.path}] {r.text}"
                  + (f"\n        model said: {said!r}" if said and said != r.text else ""))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docs", type=Path, default=CORPUS)
    ap.add_argument("--questions", type=Path, default=QUESTIONS)
    ap.add_argument("--write", action="store_true", help="store both thresholds")
    ap.add_argument("--answer", action="store_true", help="also run the real model end to end")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every end-to-end answer")
    args = ap.parse_args()

    chunks = retrieval.load_documents(args.docs)
    questions = load_questions(args.questions)
    answerable = [q for q in questions if not q.get("unanswerable")]
    unanswerable = [q for q in questions if q.get("unanswerable")]
    print(f"docs eval  ·  {args.docs}  ·  embed={config.EMBED_MODEL}  ·  "
          f"{datetime.now():%Y-%m-%d %H:%M}")
    if tuple(t for t, _, _ in TUNED) != retrieval.COMMAND_EXAMPLES:
        sys.exit("retrieval.COMMAND_EXAMPLES has drifted from the tuned set in evals/cases.py")

    known = {c.section for c in chunks}
    for q in answerable:
        bad = [s for s in q["sections"] if s not in known]
        if bad:
            sys.exit(f"question {q['q']!r} names sections not in the docs: {bad}")
        if not relevant(chunks, q):
            sys.exit(f"question {q['q']!r}: no passage in {q['sections']} contains any of "
                     f"{q['answer']}. Fix the question or the answer strings.")

    embedder = retrieval.CachedEmbedder(retrieval.OllamaEmbedder())
    try:
        embedder.embed(["warm up"], "query")
    except OSError as e:
        sys.exit(f"can't reach {config.EMBED_MODEL} through Ollama ({e}).\n"
                 f"  ollama pull {config.EMBED_MODEL}")
    retrievers = {m: retrieval.Retriever(chunks, None if m == "bm25" else embedder, m)
                  for m in ("bm25", "dense", "hybrid")}
    retrieval_table(chunks, answerable, retrievers)

    texts = list(dict.fromkeys(
        [q["q"] for q in questions] + DOC_ASKS + TRAPS + list(retrieval.COMMAND_EXAMPLES)
        + [t for t, _, _ in HELDOUT + ADVERSARIAL] + [t for t, _ in COMPOUND]))
    vec = dict(zip(texts, embedder.embed(texts, "query"), strict=True))
    docs = retrieval.Docs(retrievers["dense"], retrieval.DocsGate())

    route, route_stats = routing(docs, vec, [q["q"] for q in answerable] + DOC_ASKS,
                                 unanswerable)
    answer, answer_stats = abstention(docs, vec, answerable, unanswerable)

    if args.write:
        out = {"route": round(route, 4), "answer": round(answer, 4),
               "embed_model": embedder.name, "retrieval": "dense",
               "route_rule": "fewest misroutes, middle of the tied range",
               "answer_rule": f"highest threshold refusing <= {MAX_FALSE_REFUSE:.0%} of answerable",
               "routing": route_stats, "abstention": answer_stats,
               "fitted": f"{datetime.now():%Y-%m-%d %H:%M}"}
        config.DOCS_GATE_FILE.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nwrote {config.DOCS_GATE_FILE.name}")

    if args.answer:
        gate = retrieval.DocsGate.load(embed_model=embedder.name)
        if gate.route is None:
            sys.exit("--answer needs fitted thresholds: run with --write first")
        end_to_end(retrieval.Docs(retrievers["dense"], gate), answerable, unanswerable,
                   args.verbose)


if __name__ == "__main__":
    main()
