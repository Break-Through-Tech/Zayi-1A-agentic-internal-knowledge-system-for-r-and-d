"""Zayi 1A Research Desk: ask the team's ten papers questions in your browser.

A local web app on top of the team's pipeline. It runs each step itself and streams it
to the page, so you can watch the pipeline work:

    search   bge-small + Chroma find the 20 closest passages          (vector_store.py)
    rerank   bge-reranker-base keeps the best 5                         (reranker.py)
    cover    if even the best passage barely matches the question, stop and say the papers
             don't cover it, without spending a Gemini request (you can still ask anyway)
    write    Gemini writes the answer, streamed as it is written      (generation.py, src/app_prompts.py)
    check    Godwin's citation checks, sentence by sentence             (eval/answer_checks.py)

Three modes:
    Answer          a short answer with a citation after every claim (Niv's prompt)
    Memo            a five-section triage memo a reviewer can edit, send back with notes, and approve
    Passages only   search + rerank only: no Gemini request, no quota used

Every citation opens the paper's PDF at the cited page inside the app, with the sentence
that backs the claim highlighted. The PDFs are downloaded from arXiv the first time they
are opened and kept in .cache/papers/. The Results view shows the team's evaluation runs
(eval/results/*.jsonl) side by side, question by question.

Usage (from the repo root, after `python src/vector_store.py build`):
    python app.py               # then open http://127.0.0.1:7860
    python app.py --fake        # no Gemini requests: placeholder answers quoted from the passages
    python app.py --warm        # answer the example questions once and save them (uses quota), then exit
    python app.py --get-papers  # download the ten PDFs now so a demo never waits for arXiv, then exit

Answers are saved in .cache/answers.json and reused when the same question is asked with the
same settings, so asking it again costs no quota. The page labels a saved answer and has a
button to write a new one.
"""
import argparse
import hashlib
import json
import math
import mimetypes
import os
import re
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _sub in ("src", "eval"):
    if str(ROOT / _sub) not in sys.path:
        sys.path.insert(0, str(ROOT / _sub))

import answer_checks as ac  # noqa: E402  (Godwin's checks; no heavy dependencies)

# PDF.js ships as ES modules (.mjs); some systems don't know that extension, and a browser
# refuses to run a module served with the wrong type.
mimetypes.add_type("text/javascript", ".mjs")

UI_DIR = ROOT / "ui"
CHUNKS_PATH = ROOT / "data" / "chunks.json"
CACHE_DIR = ROOT / ".cache"
CACHE_PATH = CACHE_DIR / "answers.json"
USAGE_PATH = CACHE_DIR / "usage.json"
PAPERS_DIR = CACHE_DIR / "papers"
LOCAL_PDF_DIR = ROOT / "data" / "papers"  # used instead of downloading, if the PDFs are there
RESULTS_DIR = ROOT / "eval" / "results"
QA_FILES = {  # question sets, for the Results view and the "related questions" under an answer
    "ground_truth": ROOT / "data" / "ground_truth_qa.json",
    "unanswerable": ROOT / "eval" / "unanswerable_qa.json",
    "ours": ROOT / "eval" / "qa_pairs.json",
}
CACHE_VERSION = 2

POOL = 20  # candidates fetched from Chroma before reranking (same as rag_chain.DEFAULT_FETCH_K)
DEFAULT_K = 5
MAX_K = 10
MODES = ("answer", "memo", "search")
EMBEDDER = "bge-small-en-v1.5"
RERANKER = "bge-reranker-base"

# Reranker scores are 0-1 (sigmoid). Below MIN_MATCH no passage is about the question, so the
# app says the papers don't cover it instead of asking Gemini. The page can still ask anyway.
MIN_MATCH = float(os.getenv("ZAYI_MIN_MATCH", "0.02"))
STRONG_MATCH = 0.5
DAILY_LIMIT = int(os.getenv("ZAYI_DAILY_LIMIT", "20"))  # Gemini free tier, requests per model per day
USER_AGENT = "Zayi1AResearchDesk/1.0 (Break Through Tech AI Studio student project)"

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
MEMO_EXAMPLES = [
    {"question": "Is FlashAttention worth adopting for long-context training?", "paper": "FlashAttention"},
    {"question": "Corrective RAG and its web search fallback", "paper": "CRAG"},
    {"question": "LoRA versus full fine-tuning for adapting a large model", "paper": "LoRA"},
    {"question": "How should we evaluate our RAG pipeline?", "paper": "RAGAS"},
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
    "blank": "Gemini sent back an empty answer. Try again.",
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


# ------------------------------------------------------------------ how well the passages match
def to_probabilities(scores):
    """Reranker scores as 0-1 values. sentence-transformers already applies a sigmoid to
    bge-reranker-base; if a version returns raw logits instead, apply it here."""
    vals = [float(s) for s in scores]
    if any(v < 0 or v > 1 for v in vals):
        return [1 / (1 + math.exp(-max(min(v, 40), -40))) for v in vals]
    return vals


def coverage_of(sources):
    """('strong' | 'partial' | 'none', best match) from the reranked passages, or (None, None)."""
    matches = [s.get("match") for s in sources if s.get("match") is not None]
    if not matches:
        return None, None
    top = max(matches)
    level = "strong" if top >= STRONG_MATCH else "partial" if top >= MIN_MATCH else "none"
    return level, round(top, 4)


def percent(x):
    return "under 1%" if x < 0.01 else f"{x * 100:.0f}%"


def coverage_detail(level, top):
    label = {"strong": "Strong match", "partial": "Partial match", "none": "No good match"}[level]
    return f"{label}, best passage {percent(top)}"


def gate_message(top, selected, by_id):
    if len(selected) == 1:
        who = f"{by_id[selected[0]]['short']} doesn't seem"
    elif selected:
        who = "The selected papers don't seem"
    else:
        who = f"None of the {len(by_id)} papers seems"
    return (f"{who} to cover this question. The best passage scored {percent(top)} with the reranker, "
            "so the app didn't spend a Gemini request on it.")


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
        "title": m.get("title") or info.get("title") or pid,
        "short": info.get("short", pid),
        "family": info.get("family", "Other"),
        "year": info.get("year"),
        "page": page,
        "end_page": end,
        "pages": info.get("pages"),
        "pdf": f"{pdf}#page={page}" if page else pdf,
        "text": hit.get("text", ""),
        "similarity": None if dist is None else round(1 - float(dist), 3),
        "rerank_score": hit.get("rerank_score"),
        "match": hit.get("match"),
        "search_rank": hit.get("search_rank", n),
    }


def cited_sources(text, n_sources):
    """Valid [n] numbers in order of first use."""
    out = []
    for n in ac.cited_numbers(text):
        if 1 <= n <= n_sources and n not in out:
            out.append(n)
    return out


_BOLD_HEADING = re.compile(r"^\s*\*\*([^*]{2,80})\*\*:?\s*$")


def strip_markdown(text):
    """Drop headings (## or a line that is only **bold**) and emphasis marks, so the checks
    only see the sentences."""
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#") and not _BOLD_HEADING.match(ln)]
    return re.sub(r"\*\*|__|`", "", "\n".join(lines))


def _section_key(name):
    return re.sub(r"[^a-z ]+", "", name.lower()).strip()


def memo_structure(text, n_sources):
    """Is every memo section there, and is each one cited or marked "not covered"?"""
    from app_prompts import SECTIONS

    found = {}
    current = None
    for line in text.splitlines():
        m = re.match(r"^\s*#{1,6}\s+(.*?)\s*#*\s*$", line) or _BOLD_HEADING.match(line)
        if m:
            current = _section_key(m.group(1).replace("*", ""))
            found.setdefault(current, [])
            continue
        if current is not None:
            found[current].append(line)
    sections = []
    for name in SECTIONS:
        key = _section_key(name)
        body_key = next((k for k in found if k == key or k.startswith(key)), None)
        body = "\n".join(found.get(body_key, [])) if body_key is not None else ""
        cites = [n for n in ac.cited_numbers(body) if 1 <= n <= n_sources]
        sections.append({
            "name": name,
            "present": body_key is not None and bool(body.strip()),
            "cited": bool(cites),
            "not_covered": "not covered" in body.lower() or ac.is_no_info(body),
        })
    return {
        "sections": sections,
        "all_present": all(s["present"] for s in sections),
        "all_cited_or_marked": all(s["present"] and (s["cited"] or s["not_covered"]) for s in sections),
    }


def check_answer(text, sources, mode="answer"):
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
        if ac.is_no_info(s) or "not covered by the sources" in plain.lower():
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
    result = {
        "claims": len(claims),
        "supported": sum(1 for x in claims if x["supported"]),
        "cited": sum(1 for x in claims if x["cites"]),
        "invented": sorted({i for x in claims for i in x["invented"]}),
        "numbers_missing": sorted({v for x in claims for v in x["numbers_missing"]}),
        "said_no_info": ac.is_no_info(body, len(cited_sources(body, n))),
        "threshold": ac.SENTENCE_SUPPORT_MIN,
        "sentences": sentences,
    }
    if mode == "memo":
        result["memo"] = memo_structure(text, n)
    return result


def check_detail(checks):
    if not checks["claims"]:
        return "No claims to check"
    return f"{checks['supported']} of {checks['claims']} sentences match"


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
        lead = ("Test mode: a revised placeholder after the reviewer's notes. " if notes
                else "Test mode: this placeholder quotes the top passages instead of asking Gemini. ")
        return lead + " ".join(cite)
    lines = ["## Bottom line",
             "Test mode: a placeholder memo quoted from the top passages, not written by Gemini. " + cite[0],
             "", "## How it works"]
    lines += [f"- {c}" for c in cite[1:]] or ["- Only one passage was retrieved [1]."]
    lines += ["", "## Evidence", "Not covered by the sources.",
              "", "## Limitations",
              "Not covered by the sources. Start the app without --fake for a real memo."]
    if notes:
        lines.append(f"- Reviewer notes received: {' '.join(notes.split())[:200]}")
    lines += ["", "## Next step", "Read the top passage in full [1]."]
    return "\n".join(lines)


def _pieces(text, size=4):
    """Split text into small pieces (a few words each), keeping the whitespace, for streaming."""
    words = re.findall(r"\S+\s*|\s+", text)
    for i in range(0, len(words), size):
        yield "".join(words[i:i + size])


# ------------------------------------------------------------------ the pipeline, step by step
class Pipeline:
    """The team's pipeline split into steps, so each one can be timed and shown.

    search()           vector_store.query (bge-small + Chroma), as in rag_chain.ChromaRetriever
    rerank()           reranker.get_cross_encoder (bge-reranker-base), as in reranker.CrossEncoderReranker
    generate_stream()  Niv's prompt (generation.py) or an app prompt (app_prompts.py) -> Gemini,
                       streamed, with Godwin's backoff (gemini_client.py) until the first words arrive
    """

    def __init__(self, fake=False, fake_delay=0.03):
        self.fake = fake
        self.fake_delay = fake_delay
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
        probs = to_probabilities(scores)
        order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))[:k]
        return [{**hits[i], "rerank_score": round(float(scores[i]), 4), "match": round(probs[i], 4)}
                for i in order]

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

    def _chain(self, mode, question, hits, draft="", notes=""):
        from langchain_core.documents import Document
        from langchain_core.output_parsers import StrOutputParser

        from app_prompts import ANSWER_REVISE_PROMPT, MEMO_PROMPT, MEMO_REVISE_PROMPT
        from generation import PROMPT, format_sources

        docs = [Document(page_content=h["text"], metadata=h["metadata"]) for h in hits]
        inputs = {"question": question, "context": format_sources(docs)}
        if draft and notes:
            prompt = MEMO_REVISE_PROMPT if mode == "memo" else ANSWER_REVISE_PROMPT
            inputs.update(draft=draft, notes=notes)
        elif mode == "memo":
            prompt = MEMO_PROMPT
        else:
            prompt = PROMPT
        llm, cfg = self._gemini()
        return prompt | llm | StrOutputParser(), inputs, cfg

    def generate(self, mode, question, hits, draft="", notes=""):
        """The whole text in one go (used by tests and scripts)."""
        if self.fake:
            return placeholder_text(mode, question, [h["text"] for h in hits], notes)
        from gemini_client import invoke_with_retry

        chain, inputs, cfg = self._chain(mode, question, hits, draft, notes)
        return invoke_with_retry(chain, inputs, cfg)

    def generate_stream(self, mode, question, hits, draft="", notes=""):
        """Yield the text in pieces as Gemini writes it.

        Failures before the first piece (rate limit, overload, timeout) are retried with
        Godwin's backoff; a failure after it stops the answer, because a half-written
        answer can't be resumed.
        """
        if self.fake:
            for piece in _pieces(placeholder_text(mode, question, [h["text"] for h in hits], notes)):
                if self.fake_delay:
                    time.sleep(self.fake_delay)
                yield piece
            return
        if os.getenv("ZAYI_STREAM", "1") == "0":  # streaming off: one request, the whole text at once
            yield self.generate(mode, question, hits, draft, notes)
            return
        from gemini_client import retry_policy

        chain, inputs, cfg = self._chain(mode, question, hits, draft, notes)

        def first_piece():
            it = iter(chain.stream(inputs))
            return next(it, ""), it

        first, rest = retry_policy(cfg)(first_piece)()
        if first:
            yield first
        yield from rest


# ------------------------------------------------------------------ saved answers, usage, PDFs
def _prompt_signature():
    from app_prompts import ANSWER_REVISE_PROMPT, MEMO_PROMPT, MEMO_REVISE_PROMPT
    from generation import PROMPT

    text = "".join(repr(p.messages) for p in (PROMPT, MEMO_PROMPT, MEMO_REVISE_PROMPT, ANSWER_REVISE_PROMPT))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _index_signature():
    try:
        st = CHUNKS_PATH.stat()
        return f"{st.st_size}-{int(st.st_mtime)}"
    except OSError:
        return "none"


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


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
            _write_json(self.path, self._data)


def pacific_today():
    """Gemini's free-tier limits reset at midnight Pacific time."""
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()
    except Exception:  # no time zone database: Pacific standard time is close enough
        return (datetime.now(timezone.utc) - timedelta(hours=8)).date().isoformat()


class Usage:
    """How many answers this app has had Gemini write today (Pacific time)."""

    def __init__(self, path=USAGE_PATH, today=pacific_today):
        self.path = Path(path)
        self._today = today
        self._lock = threading.Lock()
        try:
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._data = {}

    def today(self):
        return int(self._data.get(self._today(), 0))

    def add(self):
        with self._lock:
            day = self._today()
            self._data = {day: int(self._data.get(day, 0)) + 1}
            try:
                _write_json(self.path, self._data)
            except OSError:
                pass  # the count is a convenience; never fail an answer over it


def download(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (arXiv URLs from our own metadata)
        return resp.read()


class PaperStore:
    """The papers' PDFs: data/papers/<id>.pdf if the team has them, else downloaded from
    arXiv once and kept in .cache/papers/."""

    def __init__(self, papers, folder=PAPERS_DIR, local=LOCAL_PDF_DIR, fetch=download):
        self.urls = {p["id"]: p["pdf"].split("#")[0] for p in papers}
        self.folder, self.local, self.fetch = Path(folder), Path(local), fetch
        self._locks = defaultdict(threading.Lock)

    def path(self, pid):
        local = self.local / f"{pid}.pdf"
        return local if local.exists() else self.folder / f"{pid}.pdf"

    def has(self, pid):
        p = self.path(pid)
        return p.exists() and p.stat().st_size > 1000

    def get(self, pid):
        if pid not in self.urls:
            raise KeyError(pid)
        if self.has(pid):
            return self.path(pid)
        with self._locks[pid]:
            if not self.has(pid):
                data = self.fetch(self.urls[pid])
                if not data.startswith(b"%PDF"):
                    raise ValueError("arXiv didn't send a PDF")
                self.folder.mkdir(parents=True, exist_ok=True)
                tmp = self.folder / f"{pid}.part"
                tmp.write_bytes(data)
                tmp.replace(self.folder / f"{pid}.pdf")
        return self.path(pid)


# ------------------------------------------------------------------ evaluation results
RUN_INFO = {  # file name in eval/results -> (label, what changed)
    "baseline_old_prompt": ("Baseline", "Nov 21: recursive chunks, no reranker, first prompt"),
    "final_pipeline": ("Final pipeline", "Semantic chunks, bge reranker, Niv's prompt"),
    "qa_run": ("Latest run", "The default output of eval/run_qa.py"),
}
METRICS = ["paper_hit", "cited_paper", "has_citation", "keyword_coverage", "said_no_info",
           "grounded_share", "hallucination_flag_rate", "invented_citation_rate", "abstained_correctly_rate"]


def _load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def load_questions():
    """id -> question details, with the same ids eval/run_qa.py gives them (gt01, un01, q01...)."""
    out = {}
    for name, path in QA_FILES.items():
        for i, qa in enumerate(_load_json(path, []), 1):
            qid = qa.get("id") or f"gt{i:02d}"
            out[qid] = {
                "id": qid,
                "set": name,
                "question": qa.get("question", ""),
                "paper_id": qa.get("paper_id"),
                "ground_truth": qa.get("ground_truth_answer") or qa.get("answer"),
                "keywords": qa.get("key_keywords") or [],
                "category": qa.get("category"),
            }
    return out


def related_questions():
    """Questions from the test sets, so an answer can suggest others about the same paper."""
    seen, out = set(), []
    for q in load_questions().values():
        if q["paper_id"] and q["question"] and q["question"] not in seen:
            seen.add(q["question"])
            out.append({"question": q["question"], "paper_id": q["paper_id"]})
    return out


def read_run(path):
    """Rows of one results file, one per question: the last good row wins over failed tries."""
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        rid = row.get("id")
        if not rid:
            continue
        prev = rows.get(rid)
        if prev is None or not row.get("error") or prev.get("error"):
            rows[rid] = row
    return list(rows.values())


def load_runs(folder=RESULTS_DIR):
    runs = []
    for path in Path(folder).glob("*.jsonl") if Path(folder).exists() else []:
        if "fake" in path.stem:
            continue  # dry runs with placeholder answers
        label, note = RUN_INFO.get(path.stem, (path.stem.replace("_", " ").capitalize(), ""))
        runs.append({"name": path.stem, "label": label, "note": note, "rows": read_run(path),
                     "mtime": path.stat().st_mtime})
    order = list(RUN_INFO)
    runs.sort(key=lambda r: (order.index(r["name"]) if r["name"] in order else len(order), r["mtime"]))
    return runs


def _row_result(row):
    return {
        "error": bool(row.get("error")),
        "paper_hit": row.get("paper_hit"),
        "paper_rank": row.get("paper_rank"),
        "cited_paper": row.get("cited_paper"),
        "has_citation": row.get("has_citation"),
        "said_no_info": row.get("said_no_info"),
        "keyword_coverage": row.get("keyword_coverage"),
        "grounded_share": row.get("grounded_share"),
        "hallucination_flag": row.get("hallucination_flag"),
        "abstained_correctly": row.get("abstained_correctly"),
    }


def eval_overview(runs, papers):
    from run_qa import summarize

    short = {p["id"]: p["short"] for p in papers}
    meta = load_questions()
    out_runs, by_run = [], {}
    for r in runs:
        rows = r["rows"]
        s = summarize(rows) if rows else {}
        out_runs.append({"name": r["name"], "label": r["label"], "note": r["note"], "rows": len(rows),
                         "errors": s.get("errors", 0), "metrics": {k: s.get(k) for k in METRICS}})
        by_run[r["name"]] = {row["id"]: row for row in rows}
    ids = [qid for qid in meta if any(qid in rows for rows in by_run.values())]
    ids += sorted({qid for rows in by_run.values() for qid in rows} - set(ids))
    questions = []
    for qid in ids:
        first = next(rows[qid] for rows in by_run.values() if qid in rows)
        m = meta.get(qid, {})
        pid = m.get("paper_id", first.get("paper_id"))
        questions.append({
            "id": qid,
            "question": m.get("question") or first.get("question", ""),
            "paper_id": pid,
            "paper": short.get(pid),
            "set": m.get("set"),
            "results": {name: _row_result(rows[qid]) for name, rows in by_run.items() if qid in rows},
        })
    total = sum(1 for q in meta.values() if q["set"] == "ground_truth")
    return {"runs": out_runs, "questions": questions, "total": total}


def eval_question(qid, runs, papers):
    by_id = {p["id"]: p for p in papers}
    m = load_questions().get(qid)
    out = []
    for r in runs:
        row = next((x for x in r["rows"] if x.get("id") == qid), None)
        if row is None:
            continue
        if m is None:
            m = {"id": qid, "question": row.get("question", ""), "paper_id": row.get("paper_id"),
                 "ground_truth": None, "keywords": []}
        sources = [source_view(i, {"id": s.get("id"), "text": s.get("text") or "",
                                   "metadata": {"paper_id": s.get("paper_id"), "title": s.get("title"),
                                                "page_number": s.get("page_number"), "end_page": s.get("end_page")}},
                               by_id)
                   for i, s in enumerate(row.get("sources") or [], 1)]
        answer = row.get("answer") or ""
        out.append({
            "name": r["name"], "label": r["label"], "note": r["note"],
            "answer": answer, "error": row.get("error"),
            "sources": sources,
            "checks": check_answer(answer, sources) if answer and sources else None,
            "result": _row_result(row),
        })
    if m is None:
        return None
    pid = m.get("paper_id")
    return {**m, "paper": by_id.get(pid, {}).get("short"), "runs": out}


# ------------------------------------------------------------------ one question, as a stream of events
def _step(step_id, state, **extra):
    return {"type": "step", "id": step_id, "state": state, **extra}


def _ms(t):
    return int((time.perf_counter() - t) * 1000)


def _replay(saved, mode, use_rerank, t_all):
    """A saved answer: the same events as a fresh one, without searching or asking Gemini."""
    sources = saved["sources"]
    for sid in ("search", "rerank") if use_rerank else ("search",):
        yield _step(sid, "cached")
    yield {"type": "sources", "sources": sources, "reranked": use_rerank}
    level, top = coverage_of(sources) if use_rerank else (None, None)
    if level:
        yield {"type": "coverage", "level": level, "top": top}
        yield _step("cover", "done", detail=coverage_detail(level, top))
    yield _step("write", "cached", detail="saved answer")
    yield {"type": "answer", "mode": mode, "text": saved["text"],
           "citations": cited_sources(saved["text"], len(sources)),
           "cached": True, "saved_at": saved.get("saved_at"), "model": saved.get("model")}
    checks = check_answer(saved["text"], sources, mode)
    yield _step("check", "done", ms=0, detail=check_detail(checks))
    yield {"type": "checks", **checks}
    yield {"type": "done", "ms": _ms(t_all)}


def ask_events(req, pipeline, papers, cache=None, lock=None, usage=None):
    """Run one question and yield the events the page draws, in order.

    req: {"question", "mode": answer|memo|search, "k", "rerank", "papers": [ids],
          "draft" + "notes" (rewrite a previous answer or memo to address the notes),
          "fresh" (skip the saved answer), "force" (ask Gemini even if no passage matches)}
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
    draft = str(req.get("draft") or "").strip()[:20000] if mode != "search" else ""
    notes = str(req.get("notes") or "").strip()[:4000] if mode != "search" else ""
    if not (draft and notes):
        draft = notes = ""
    force = bool(req.get("force"))

    if not question:
        yield error_event("input")
        yield {"type": "done", "ms": _ms(t_all)}
        return
    yield {"type": "start", "question": question, "mode": mode, "k": k, "rerank": use_rerank,
           "papers": selected, "revision": bool(draft), "force": force}

    key = None
    if cache is not None and mode != "search":
        key = cache.key(mode=mode, q=question.lower(), k=k, rerank=use_rerank, papers=sorted(selected),
                        draft=draft, notes=notes, model=pipeline.model_label)
        saved = None if req.get("fresh") else cache.get(key)
        if saved:
            yield from _replay(saved, mode, use_rerank, t_all)
            return

    # The lock is held only while a local model runs (never across a yield), so a browser
    # that closes mid-answer can't leave it locked. Gemini calls don't need it.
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

    # 3. do the passages cover the question at all?
    level, top = coverage_of(sources) if reranked else (None, None)
    if level:
        yield {"type": "coverage", "level": level, "top": top}
    if mode == "search":
        yield {"type": "done", "ms": _ms(t_all)}
        return
    if level:
        yield _step("cover", "done", ms=0, detail=coverage_detail(level, top))
        if level == "none" and not force:
            yield {"type": "gate", "top": top, "message": gate_message(top, selected, by_id)}
            yield {"type": "done", "ms": _ms(t_all)}
            return

    # 4. write, streamed
    yield _step("write", "running", detail=pipeline.model_label)
    t = time.perf_counter()
    parts = []
    try:
        for piece in pipeline.generate_stream(mode, question, final, draft=draft, notes=notes):
            if piece:
                parts.append(piece)
                yield {"type": "delta", "text": piece}
    except Exception as exc:
        yield _step("write", "failed")
        yield error_event(classify(exc), exc, "write")
        yield {"type": "done", "ms": _ms(t_all)}
        return
    text = "".join(parts).strip()
    if not text:
        yield _step("write", "failed")
        yield error_event("blank", step="write")
        yield {"type": "done", "ms": _ms(t_all)}
        return
    yield _step("write", "done", ms=_ms(t), detail=pipeline.model_label)
    if usage is not None and not pipeline.fake:
        usage.add()

    saved_at = datetime.now().astimezone().isoformat(timespec="seconds")
    yield {"type": "answer", "mode": mode, "text": text, "citations": cited_sources(text, len(sources)),
           "cached": False, "saved_at": saved_at, "model": pipeline.model_label}
    if key is not None and not pipeline.fake:
        cache.put(key, {"text": text, "sources": sources, "saved_at": saved_at, "model": pipeline.model_label,
                        "mode": mode, "question": question})

    # 5. check
    t = time.perf_counter()
    checks = check_answer(text, sources, mode)
    yield _step("check", "done", ms=_ms(t), detail=check_detail(checks))
    yield {"type": "checks", **checks}
    yield {"type": "done", "ms": _ms(t_all)}


# ------------------------------------------------------------------ web app
def create_app(pipeline, papers, cache=None, lock=None, usage=None, store=None, results_dir=RESULTS_DIR):
    """`lock` lets one question (or the start-up model loading) use the local models at a time."""
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    from app_prompts import SECTIONS

    app = FastAPI(title="Zayi 1A Research Desk", docs_url=None, redoc_url=None, openapi_url=None)
    lock = lock or threading.Lock()
    store = store or PaperStore(papers)
    related = related_questions()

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
            "memo_examples": MEMO_EXAMPLES,
            "related": related,
            "sections": SECTIONS,
            "model": pipeline.model_label,
            "fake": pipeline.fake,
            "embedder": EMBEDDER,
            "reranker": RERANKER,
            "pool": POOL,
            "default_k": DEFAULT_K,
            "min_match": MIN_MATCH,
            "daily_limit": DAILY_LIMIT,
        }

    @app.get("/api/status")
    def status():
        return {**pipeline.state, "gemini_today": usage.today() if usage is not None else None}

    @app.post("/api/ask")
    async def ask(request: Request):
        try:
            req = await request.json()
        except ValueError:
            req = {}

        def stream():
            for ev in ask_events(req if isinstance(req, dict) else {}, pipeline, papers, cache, lock, usage):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/check")
    async def check(request: Request):
        """Re-run the citation check on text the reviewer edited (no Gemini request)."""
        try:
            body = await request.json()
        except ValueError:
            body = {}
        body = body if isinstance(body, dict) else {}
        sources = [{"text": str(s.get("text") or "")} for s in (body.get("sources") or [])[:MAX_K]
                   if isinstance(s, dict)]
        mode = "memo" if body.get("mode") == "memo" else "answer"
        return check_answer(str(body.get("text") or "")[:20000], sources, mode)

    @app.get("/api/pdf/{paper_id}")
    def pdf(paper_id: str):
        try:
            path = store.get(paper_id)
        except KeyError:
            return JSONResponse({"error": "There's no paper with that id."}, status_code=404)
        except Exception as exc:  # offline, arXiv down, not a PDF
            return JSONResponse({"error": f"Couldn't download the PDF from arXiv ({type(exc).__name__})."},
                                status_code=502)
        return FileResponse(path, media_type="application/pdf", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/eval")
    def evaluation():
        return eval_overview(load_runs(results_dir), papers)

    @app.get("/api/eval/{qid}")
    def evaluation_question(qid: str):
        found = eval_question(qid, load_runs(results_dir), papers)
        if found is None:
            return JSONResponse({"error": "No saved results for that question."}, status_code=404)
        return found

    app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")
    return app


def warm_examples(pipeline, papers, cache, usage=None):
    """Answer each example question once and save it, so a demo shows it instantly."""
    print(f"Answering {len(EXAMPLES)} example questions (up to {len(EXAMPLES)} Gemini requests)...")
    for ex in EXAMPLES:
        result = "?"
        for ev in ask_events({"question": ex["question"], "mode": "answer"}, pipeline, papers, cache, usage=usage):
            if ev["type"] == "answer":
                result = "already saved" if ev["cached"] else "saved"
            elif ev["type"] == "gate":
                result = "skipped: no passage matched"
            elif ev["type"] == "error":
                result = f"failed: {ev['message']}"
        print(f"  [{result}] {ex['question']}")


def get_papers(papers, store):
    print(f"Downloading the {len(papers)} PDFs into {store.folder} (skipping any already there)...")
    for p in papers:
        try:
            had = store.has(p["id"])
            path = store.get(p["id"])
            print(f"  [{'already there' if had else 'saved'}] {p['short']}: {path.stat().st_size // 1024} KB")
            if not had:
                time.sleep(1)  # be polite to arXiv between downloads
        except Exception as exc:
            print(f"  [failed: {type(exc).__name__}: {exc}] {p['short']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true", help="no Gemini calls: placeholder answers from the passages")
    parser.add_argument("--warm", action="store_true", help="answer and save the example questions, then exit")
    parser.add_argument("--get-papers", action="store_true", help="download the ten PDFs from arXiv, then exit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    papers = load_papers()
    if args.get_papers:
        get_papers(papers, PaperStore(papers))
        return
    pipeline = Pipeline(fake=args.fake)
    cache = None if args.fake else AnswerCache()
    usage = Usage()
    if args.warm:
        if args.fake:
            parser.error("--warm saves real Gemini answers, so it can't be combined with --fake")
        warm_examples(pipeline, papers, cache, usage)
        return

    import uvicorn

    lock = threading.Lock()

    def warm_up():
        with lock:
            pipeline.warm_up()

    threading.Thread(target=warm_up, daemon=True).start()
    print(f"Zayi 1A Research Desk: open http://{args.host}:{args.port} in your browser (Ctrl+C to stop)")
    if args.fake:
        print("Test mode: answers are placeholders quoted from the passages; no Gemini quota is used.")
    uvicorn.run(create_app(pipeline, papers, cache, lock, usage), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
