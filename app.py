"""Zayi Research Desk: ask the papers questions in your browser.

A small local web app on top of the team's pipeline. It runs each step itself
(search -> rerank -> Gemini -> citation check) and streams the steps to the page,
so you can watch the pipeline work, open every cited passage at its page in the
PDF, and see which sentences the citation check could not match to a passage.

Three modes:
    Answer          a short answer with a citation after every claim (Niv's prompt, generation.py)
    Memo            a "Draft Triage Memo" a reviewer can revise and approve (src/memo.py)
    Passages only   search + rerank only: no Gemini call, no quota used

Usage (from the repo root, after `python src/vector_store.py build`):
    python app.py              # then open http://127.0.0.1:7860
    python app.py --fake       # no Gemini calls: placeholder answers quoted from the passages
    python app.py --warm       # answer the example questions once and save them (uses quota),
                               # so a demo shows them instantly; then exit

Answers are saved in .cache/answers.json and reused when the same question is asked
with the same settings, so asking it again costs no quota. The page labels a saved
answer and has a button to regenerate it.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _sub in ("src", "eval"):
    if str(ROOT / _sub) not in sys.path:
        sys.path.insert(0, str(ROOT / _sub))

import answer_checks as ac  # noqa: E402  (Godwin's checks; no heavy dependencies)

UI_DIR = ROOT / "ui"
CHUNKS_PATH = ROOT / "data" / "chunks.json"
CACHE_PATH = ROOT / ".cache" / "answers.json"
CACHE_VERSION = 1

POOL = 20  # candidates fetched from Chroma before reranking (same as rag_chain.DEFAULT_FETCH_K)
DEFAULT_K = 5
MAX_K = 10
MODES = ("answer", "memo", "search")
EMBEDDER = "bge-small-en-v1.5"
RERANKER = "bge-reranker-base"

# arXiv id -> (short name, family). The family sets the paper's colour in the page.
PAPER_INFO = {
    "2005.11401": ("RAG", "RAG methods"),
    "2312.10997": ("RAG survey", "RAG methods"),
    "2310.11511": ("Self-RAG", "RAG methods"),
    "2401.15884": ("CRAG", "RAG methods"),
    "2004.04906": ("DPR", "Retrieval"),
    "2210.03629": ("ReAct", "Agents"),
    "2307.03172": ("Lost in the Middle", "Long context"),
    "2309.15217": ("RAGAS", "Evaluation"),
    "2106.09685": ("LoRA", "Efficiency"),
    "2205.14135": ("FlashAttention", "Efficiency"),
}

EXAMPLES = [
    {"question": "What is the parameter count of the BART-large generator in RAG?", "paper": "RAG"},
    {"question": "How does LoRA cut the number of trainable parameters?", "paper": "LoRA"},
    {"question": "What are reflection tokens in Self-RAG?", "paper": "Self-RAG"},
    {"question": "Why does FlashAttention use less memory than standard attention?", "paper": "FlashAttention"},
    {"question": "What happens when the relevant passage is in the middle of a long context?",
     "paper": "Lost in the Middle"},
    {"question": "How does CRAG decide whether retrieved documents can be trusted?", "paper": "CRAG"},
]

ERROR_TEXT = {
    "quota": ("Gemini's free daily limit is used up, so there's no written answer this time. "
              "The passages are still the best matches. The limit resets at midnight Pacific time."),
    "overloaded": ("Gemini didn't respond in time because it's overloaded. "
                   "Try again in a few seconds, or switch to Passages only."),
    "key": ("No Gemini API key found. Add GOOGLE_API_KEY to the .env file in the repo folder "
            "to get answers. Passages only still works."),
    "store": "The passage index isn't built yet. Run python src/vector_store.py build, then reload this page.",
    "input": "Type a question first.",
    "empty": "No passages matched. Try searching all papers or rewording the question.",
    "other": "Something went wrong: {detail}",
}


# ------------------------------------------------------------------ papers
def load_papers(path=CHUNKS_PATH):
    """One entry per paper, in PAPER_INFO order, built from the chunk metadata."""
    with open(path, encoding="utf-8") as f:
        chunks = json.load(f)
    papers = {}
    for c in chunks:
        m = c["metadata"]
        pid = m["paper_id"]
        if pid not in papers:
            short, family = PAPER_INFO.get(pid, (m["title"].split(":")[0], "Other"))
            papers[pid] = {
                "id": pid,
                "title": m["title"],
                "short": short,
                "family": family,
                "year": 2000 + int(pid[:2]) if pid[:2].isdigit() else None,
                "pages": m.get("total_pages"),
                "pdf": m.get("pdf_url") or f"https://arxiv.org/pdf/{pid}",
                "passages": 0,
            }
        papers[pid]["passages"] += 1
    order = list(PAPER_INFO)
    return sorted(papers.values(), key=lambda p: order.index(p["id"]) if p["id"] in order else len(order))


def where_filter(papers, all_ids):
    """Chroma filter for the selected papers. None means search every paper."""
    ids = [p for p in dict.fromkeys(papers or []) if p in all_ids]
    if not ids or len(ids) == len(all_ids):
        return None
    if len(ids) == 1:
        return {"paper_id": ids[0]}
    return {"paper_id": {"$in": ids}}


# ------------------------------------------------------------------ sources, citations, checks
def source_view(n, hit, papers_by_id):
    """What the page needs to show one passage."""
    m = hit.get("metadata", {})
    pid = m.get("paper_id", "")
    info = papers_by_id.get(pid, {})
    page = int(m.get("page_number") or 0)
    end = int(m.get("end_page") or page)
    pdf = m.get("pdf_url") or info.get("pdf") or f"https://arxiv.org/pdf/{pid}"
    dist = hit.get("distance")
    return {
        "n": n,
        "id": hit.get("id"),
        "paper_id": pid,
        "title": m.get("title", pid),
        "short": info.get("short", pid),
        "family": info.get("family", "Other"),
        "year": info.get("year"),
        "page": page,
        "end_page": end,
        "pdf": f"{pdf}#page={page}" if page else pdf,
        "text": hit.get("text", ""),
        "similarity": None if dist is None else round(1 - float(dist), 3),
        "rerank_score": hit.get("rerank_score"),
        "search_rank": hit.get("search_rank", n),
    }


def cited_sources(text, n_sources):
    """Valid [n] numbers in order of first use."""
    out = []
    for n in ac.cited_numbers(text):
        if 1 <= n <= n_sources and n not in out:
            out.append(n)
    return out


def strip_markdown(text):
    """Drop headings and emphasis marks so the checks only see the sentences."""
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    return re.sub(r"\*\*|__|`", "", "\n".join(lines))


def check_answer(text, sources):
    """Godwin's citation and grounding checks, per sentence, for the page.

    A sentence is "supported" when enough of its words appear in the passage(s) it
    cites (or in any passage, if it cites none). This is a word-overlap hint, not a
    verdict: it can flag a correct paraphrase and miss a wrong claim.
    """
    body = strip_markdown(text)
    n = len(sources)
    texts = [s["text"] for s in sources]
    all_text = "\n".join(texts)
    srcs = [{"text": t} for t in texts]
    sentences = []
    for s in ac.split_sentences(body):
        plain = re.sub(r"\s+", " ", ac.strip_citations(s)).strip()
        if not plain:
            continue
        if ac.is_no_info(s):
            sentences.append({"text": plain, "kind": "no_info"})
            continue
        markers = list(dict.fromkeys(ac.cited_numbers(s)))
        cites = [i for i in markers if 1 <= i <= n]
        ref = "\n".join(texts[i - 1] for i in cites) if cites else all_text
        grounding = ac.check_grounding({"answer": s, "sources": srcs})
        sentences.append({
            "text": plain,
            "kind": "claim",
            "cites": cites,
            "invented": [i for i in markers if not 1 <= i <= n],
            "support": round(ac.lexical_support(s, ref), 2),
            "supported": not grounding["unsupported_sentences"],
            "numbers_missing": grounding["unsupported_numbers"],
        })
    claims = [x for x in sentences if x["kind"] == "claim"]
    return {
        "claims": len(claims),
        "supported": sum(1 for x in claims if x["supported"]),
        "cited": sum(1 for x in claims if x["cites"]),
        "invented": sorted({i for x in claims for i in x["invented"]}),
        "numbers_missing": sorted({v for x in claims for v in x["numbers_missing"]}),
        "said_no_info": ac.is_no_info(body, len(cited_sources(body, n))),
        "threshold": ac.SENTENCE_SUPPORT_MIN,
        "sentences": sentences,
    }


# ------------------------------------------------------------------ errors
def classify(exc):
    """Sort an exception into the cases the page explains."""
    name, msg = type(exc).__name__, str(exc)
    upper = msg.upper()
    if name == "MissingAPIKeyError":
        return "key"
    if "RESOURCE_EXHAUSTED" in upper or "429" in msg or "QUOTA" in upper:
        return "quota"
    if isinstance(exc, TimeoutError) or any(
            t in upper for t in ("503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED", "TIMED OUT", "TIMEOUT")):
        return "overloaded"
    if "does not exist" in msg.lower() or name in ("NotFoundError", "InvalidCollectionException"):
        return "store"
    return "other"


def error_event(kind, exc=None, step=None):
    detail = f"{type(exc).__name__}: {str(exc)[:240]}" if exc is not None else ""
    return {"type": "error", "kind": kind, "step": step, "message": ERROR_TEXT[kind].format(detail=detail)}


# ------------------------------------------------------------------ test-mode text
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def best_sentence(question, text):
    """The passage sentence that shares the most words with the question."""
    q = ac.content_tokens(question)
    sents = [s.strip() for s in _SENTENCE_SPLIT.split(" ".join(text.split())) if 40 <= len(s.strip()) <= 320]
    if not sents:
        return " ".join(text.split())[:240]
    return max(sents, key=lambda s: len(ac.content_tokens(s) & q))


def placeholder_text(mode, question, texts, notes=""):
    """--fake mode: quote the top passages instead of calling Gemini (no quota)."""
    picks = [best_sentence(question, t).rstrip(".") for t in texts[:3]]
    cite = [f"{p} [{i}]." for i, p in enumerate(picks, 1)]
    if mode != "memo":
        return "Test mode: this placeholder quotes the top passages instead of asking Gemini. " + " ".join(cite)
    lines = ["## Bottom line",
             "Test mode: a placeholder memo quoted from the top passages, not written by Gemini. " + cite[0],
             "", "## Key findings"]
    lines += [f"- {c}" for c in cite[1:]] or ["- Only one passage was retrieved [1]."]
    lines += ["", "## Caveats and open questions",
              "- This is placeholder text; start the app without --fake for a real memo."]
    if notes:
        lines.append(f"- Reviewer notes received: {notes}")
    lines += ["", "## Next step", "Read the top passage in full [1]."]
    return "\n".join(lines)


# ------------------------------------------------------------------ the pipeline, step by step
class Pipeline:
    """The team's pipeline split into steps, so each one can be timed and shown.

    search()   vector_store.query (bge-small + Chroma), as in rag_chain.ChromaRetriever
    rerank()   reranker.get_cross_encoder (bge-reranker-base), as in reranker.CrossEncoderReranker
    generate() Niv's prompt (generation.py) or the memo prompt (memo.py) -> Gemini with
               Godwin's backoff (gemini_client.py)
    """

    def __init__(self, fake=False):
        self.fake = fake
        self._collection = None
        self._llm = None
        self._cfg = None
        self.state = {"ready": False, "stage": "Starting", "error": None}

    @property
    def model_label(self):
        if self.fake:
            return "test mode (no Gemini)"
        from config import GeminiConfig

        return os.getenv("GEMINI_MODEL") or GeminiConfig.__dataclass_fields__["model"].default

    def _get_collection(self):
        import vector_store

        if self._collection is None:
            self._collection = vector_store.get_collection()
        return self._collection

    def warm_up(self):
        """Load the index and both models up front, so the first question is fast."""
        try:
            import vector_store
            import reranker

            self.state.update(stage="Opening the passage index")
            count = self._get_collection().count()
            self.state.update(stage="Loading the search model")
            vector_store.get_model().encode(["warm up"], normalize_embeddings=True)
            self.state.update(stage="Loading the reranker")
            reranker.get_cross_encoder().predict([("warm up", "warm up")])
            self.state.update(ready=True, stage="Ready", passages=count, error=None)
        except Exception as exc:  # shown in the page instead of crashing the server
            kind = classify(exc)
            self.state.update(ready=False, stage="Error", kind=kind,
                              error=error_event(kind, exc)["message"])

    def search(self, question, n, where=None):
        import vector_store

        hits = vector_store.query(question, k=n, where=where, collection=self._get_collection())
        for i, h in enumerate(hits, 1):
            h["search_rank"] = i
        return hits

    def rerank(self, question, hits, k):
        import reranker

        scores = reranker.get_cross_encoder().predict([(question, h["text"]) for h in hits])
        order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))[:k]
        return [{**hits[i], "rerank_score": round(float(scores[i]), 3)} for i in order]

    def _gemini(self):
        if self._llm is None:
            from config import load_config
            from gemini_client import get_llm

            # Fail fast in a live demo; the GEMINI_* environment variables still win.
            overrides = {}
            if not os.getenv("GEMINI_MAX_ATTEMPTS"):
                overrides["max_attempts"] = 3
            if not os.getenv("GEMINI_WAIT_MAX"):
                overrides["wait_max"] = 8.0
            self._cfg = load_config(**overrides)
            self._llm = get_llm(self._cfg)
        return self._llm, self._cfg

    def generate(self, mode, question, hits, draft="", notes=""):
        if self.fake:
            return placeholder_text(mode, question, [h["text"] for h in hits], notes)
        from langchain_core.documents import Document
        from langchain_core.output_parsers import StrOutputParser

        from gemini_client import invoke_with_retry
        from generation import PROMPT, format_sources
        from memo import MEMO_PROMPT, REVISE_PROMPT

        docs = [Document(page_content=h["text"], metadata=h["metadata"]) for h in hits]
        inputs = {"question": question, "context": format_sources(docs)}
        if mode == "memo" and draft and notes:
            prompt = REVISE_PROMPT
            inputs.update(draft=draft, notes=notes)
        elif mode == "memo":
            prompt = MEMO_PROMPT
        else:
            prompt = PROMPT
        llm, cfg = self._gemini()
        return invoke_with_retry(prompt | llm | StrOutputParser(), inputs, cfg)


# ------------------------------------------------------------------ saved answers
def _prompt_signature():
    from generation import PROMPT
    from memo import MEMO_PROMPT, REVISE_PROMPT

    text = "".join(repr(p.messages) for p in (PROMPT, MEMO_PROMPT, REVISE_PROMPT))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _index_signature():
    try:
        st = CHUNKS_PATH.stat()
        return f"{st.st_size}-{int(st.st_mtime)}"
    except OSError:
        return "none"


class AnswerCache:
    """Answers (with their passages) saved to disk, keyed by question and settings."""

    def __init__(self, path=CACHE_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        try:
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._data = {}
        self._sig = None

    def key(self, **settings):
        if self._sig is None:
            self._sig = f"{_prompt_signature()}-{_index_signature()}"
        payload = json.dumps({"v": CACHE_VERSION, "sig": self._sig, **settings}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:24]

    def get(self, key):
        return self._data.get(key)

    def put(self, key, value):
        with self._lock:
            self._data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)


# ------------------------------------------------------------------ one question, as a stream of events
def _step(step_id, state, **extra):
    return {"type": "step", "id": step_id, "state": state, **extra}


def _ms(t):
    return int((time.perf_counter() - t) * 1000)


def ask_events(req, pipeline, papers, cache=None, lock=None):
    """Run one question and yield the events the page draws, in order.

    req: {"question", "mode": answer|memo|search, "k", "rerank", "papers": [ids],
          "draft", "notes" (memo revisions), "fresh" (skip the saved answer)}
    Errors become "error" events, so the page always gets an explanation and a "done".
    """
    t_all = time.perf_counter()
    lock = lock or threading.Lock()
    by_id = {p["id"]: p for p in papers}
    question = re.sub(r"\s+", " ", str(req.get("question") or "")).strip()[:1000]
    mode = req.get("mode") if req.get("mode") in MODES else "answer"
    try:
        k = max(1, min(MAX_K, int(req.get("k") or DEFAULT_K)))
    except (TypeError, ValueError):
        k = DEFAULT_K
    use_rerank = bool(req.get("rerank", True))
    selected = [p for p in dict.fromkeys(req.get("papers") or []) if p in by_id]
    if len(selected) == len(by_id):
        selected = []
    draft = str(req.get("draft") or "").strip() if mode == "memo" else ""
    notes = str(req.get("notes") or "").strip() if mode == "memo" else ""

    if not question:
        yield error_event("input")
        yield {"type": "done", "ms": _ms(t_all)}
        return
    yield {"type": "start", "question": question, "mode": mode, "k": k, "rerank": use_rerank,
           "papers": selected, "revision": bool(draft and notes)}

    key = None
    if cache is not None and mode != "search":
        key = cache.key(mode=mode, q=question.lower(), k=k, rerank=use_rerank, papers=sorted(selected),
                        draft=draft, notes=notes, model=pipeline.model_label)
        saved = None if req.get("fresh") else cache.get(key)
        if saved:
            for sid in ("search", "rerank") if use_rerank else ("search",):
                yield _step(sid, "cached")
            yield {"type": "sources", "sources": saved["sources"], "reranked": use_rerank}
            yield _step("write", "cached", detail="saved answer")
            yield {"type": "answer", "mode": mode, "text": saved["text"],
                   "citations": cited_sources(saved["text"], len(saved["sources"])),
                   "cached": True, "saved_at": saved.get("saved_at"), "model": saved.get("model")}
            checks = check_answer(saved["text"], saved["sources"])
            yield _step("check", "done", ms=0, detail=f"{checks['supported']} of {checks['claims']} sentences match")
            yield {"type": "checks", **checks}
            yield {"type": "done", "ms": _ms(t_all)}
            return

    # The lock is held only while a model runs (never across a yield), so a browser that
    # closes mid-answer can't leave it locked.
    # 1. search
    yield _step("search", "running")
    t = time.perf_counter()
    try:
        with lock:
            hits = pipeline.search(question, POOL if use_rerank else k, where_filter(selected, list(by_id)))
    except Exception as exc:
        yield _step("search", "failed")
        yield error_event(classify(exc), exc, "search")
        yield {"type": "done", "ms": _ms(t_all)}
        return
    n_papers = len({h["metadata"].get("paper_id") for h in hits})
    yield _step("search", "done", ms=_ms(t),
                detail=f"{len(hits)} candidates from {n_papers} paper{'s' if n_papers != 1 else ''}")
    if not hits:
        yield error_event("empty", step="search")
        yield {"type": "done", "ms": _ms(t_all)}
        return

    # 2. rerank
    final = hits[:k]
    reranked = False
    if use_rerank:
        yield _step("rerank", "running")
        t = time.perf_counter()
        try:
            with lock:
                final = pipeline.rerank(question, hits, k)
            reranked = True
            promoted = sum(1 for h in final if h.get("search_rank", 0) > k)
            detail = f"Kept the best {len(final)} of {len(hits)}"
            if promoted:
                detail += f", {promoted} from below the top {k}"
            yield _step("rerank", "done", ms=_ms(t), detail=detail)
        except Exception as exc:
            final = hits[:k]
            yield _step("rerank", "failed")
            yield {"type": "notice",
                   "message": f"The reranker failed ({type(exc).__name__}), so passages are in search order."}
    sources = [source_view(i, h, by_id) for i, h in enumerate(final, 1)]
    yield {"type": "sources", "sources": sources, "reranked": reranked}
    if mode == "search":
        yield {"type": "done", "ms": _ms(t_all)}
        return

    # 3. write
    yield _step("write", "running", detail=pipeline.model_label)
    t = time.perf_counter()
    try:
        with lock:
            text = pipeline.generate(mode, question, final, draft=draft, notes=notes)
    except Exception as exc:
        yield _step("write", "failed")
        yield error_event(classify(exc), exc, "write")
        yield {"type": "done", "ms": _ms(t_all)}
        return
    yield _step("write", "done", ms=_ms(t), detail=pipeline.model_label)

    saved_at = datetime.now().astimezone().isoformat(timespec="seconds")
    yield {"type": "answer", "mode": mode, "text": text, "citations": cited_sources(text, len(sources)),
           "cached": False, "saved_at": saved_at, "model": pipeline.model_label}
    if key is not None and not pipeline.fake:
        cache.put(key, {"text": text, "sources": sources, "saved_at": saved_at, "model": pipeline.model_label,
                        "mode": mode, "question": question})

    # 4. check
    t = time.perf_counter()
    checks = check_answer(text, sources)
    yield _step("check", "done", ms=_ms(t), detail=f"{checks['supported']} of {checks['claims']} sentences match")
    yield {"type": "checks", **checks}
    yield {"type": "done", "ms": _ms(t_all)}


# ------------------------------------------------------------------ web app
def create_app(pipeline, papers, cache=None, lock=None):
    """`lock` lets one question (or the start-up model loading) use the models at a time."""
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="Zayi Research Desk", docs_url=None, redoc_url=None, openapi_url=None)
    lock = lock or threading.Lock()

    @app.get("/")
    def index():
        return FileResponse(UI_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/info")
    def info():
        return {
            "papers": papers,
            "passages": sum(p["passages"] for p in papers),
            "pages": sum(p["pages"] or 0 for p in papers),
            "examples": EXAMPLES,
            "model": pipeline.model_label,
            "fake": pipeline.fake,
            "embedder": EMBEDDER,
            "reranker": RERANKER,
            "pool": POOL,
            "default_k": DEFAULT_K,
        }

    @app.get("/api/status")
    def status():
        return pipeline.state

    @app.post("/api/ask")
    async def ask(request: Request):
        try:
            req = await request.json()
        except ValueError:
            req = {}

        def stream():
            for ev in ask_events(req if isinstance(req, dict) else {}, pipeline, papers, cache, lock):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")
    return app


def warm_examples(pipeline, papers, cache):
    """Answer each example question once and save it, so a demo shows it instantly."""
    print(f"Answering {len(EXAMPLES)} example questions (up to {len(EXAMPLES)} Gemini requests)...")
    for ex in EXAMPLES:
        result = "?"
        for ev in ask_events({"question": ex["question"], "mode": "answer"}, pipeline, papers, cache):
            if ev["type"] == "answer":
                result = "already saved" if ev["cached"] else "saved"
            elif ev["type"] == "error":
                result = f"failed: {ev['message']}"
        print(f"  [{result}] {ex['question']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true", help="no Gemini calls: placeholder answers from the passages")
    parser.add_argument("--warm", action="store_true", help="answer and save the example questions, then exit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    papers = load_papers()
    pipeline = Pipeline(fake=args.fake)
    cache = None if args.fake else AnswerCache()
    if args.warm:
        if args.fake:
            parser.error("--warm saves real Gemini answers, so it can't be combined with --fake")
        warm_examples(pipeline, papers, cache)
        return

    import uvicorn

    lock = threading.Lock()

    def warm_up():
        with lock:
            pipeline.warm_up()

    threading.Thread(target=warm_up, daemon=True).start()
    print(f"Zayi Research Desk: open http://{args.host}:{args.port} in your browser (Ctrl+C to stop)")
    if args.fake:
        print("Test mode: answers are placeholders quoted from the passages; no Gemini quota is used.")
    uvicorn.run(create_app(pipeline, papers, cache, lock), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
