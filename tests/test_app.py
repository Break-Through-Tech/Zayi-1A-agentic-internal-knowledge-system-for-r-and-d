"""Tests for the web app backend (app.py).

Nothing here needs the Chroma store, the embedding or reranker models, an API key or
Gemini quota: the pipeline (or the modules it imports) is replaced with fakes.

Run from the repo root:
    pytest -v tests/test_app.py
"""
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app  # noqa: E402

LORA = "2106.09685"
FLASH = "2205.14135"
PAPERS = [
    {"id": LORA, "title": "LoRA: Low-Rank Adaptation of Large Language Models", "short": "LoRA",
     "family": "Efficiency", "year": 2021, "pages": 26, "pdf": f"https://arxiv.org/pdf/{LORA}.pdf", "passages": 7},
    {"id": FLASH, "title": "FlashAttention", "short": "FlashAttention",
     "family": "Efficiency", "year": 2022, "pages": 34, "pdf": f"https://arxiv.org/pdf/{FLASH}.pdf", "passages": 2},
]


def _hit(i, pid=LORA, text=None):
    return {
        "id": f"{pid}_{i:04d}",
        "distance": round(0.1 * i, 2),
        "text": text or (f"Passage {i}. LoRA freezes the pretrained model weights and injects trainable "
                         "rank decomposition matrices into each layer of the Transformer."),
        "metadata": {"paper_id": pid, "title": "LoRA: Low-Rank Adaptation of Large Language Models",
                     "page_number": i, "end_page": i + 1, "pdf_url": f"https://arxiv.org/pdf/{pid}.pdf"},
    }


class FakePipeline:
    """Same methods as app.Pipeline; records what it was asked to do."""
    fake = False
    model_label = "fake-model"

    def __init__(self, hits=None, answer="LoRA freezes the pretrained model weights [1]. "
                                         "It injects trainable rank decomposition matrices [2].",
                 gen_error=None, search_error=None, rerank_error=None):
        self.hits = hits if hits is not None else [_hit(i) for i in range(1, 8)]
        self.answer = answer
        self.gen_error, self.search_error, self.rerank_error = gen_error, search_error, rerank_error
        self.calls = {"search": [], "rerank": 0, "generate": []}
        self.state = {"ready": True, "stage": "Ready"}

    def search(self, question, n, where=None):
        self.calls["search"].append({"n": n, "where": where})
        if self.search_error:
            raise self.search_error
        hits = [dict(h) for h in self.hits[:n]]
        for i, h in enumerate(hits, 1):
            h["search_rank"] = i
        return hits

    def rerank(self, question, hits, k):
        self.calls["rerank"] += 1
        if self.rerank_error:
            raise self.rerank_error
        return [{**h, "rerank_score": 1.0} for h in list(reversed(hits))[:k]]  # last becomes first

    def generate(self, mode, question, hits, draft="", notes=""):
        self.calls["generate"].append({"mode": mode, "draft": draft, "notes": notes, "n": len(hits)})
        if self.gen_error:
            raise self.gen_error
        return self.answer


def run(req, pipeline=None, cache=None):
    pipeline = pipeline or FakePipeline()
    return list(app.ask_events(req, pipeline, PAPERS, cache)), pipeline


def kinds(events):
    return [e["type"] for e in events]


def steps(events):
    return [(e["id"], e["state"]) for e in events if e["type"] == "step"]


def first(events, kind):
    return next(e for e in events if e["type"] == kind)


# ------------------------------------------------------------------ the event stream
def test_answer_streams_every_step_in_order():
    events, pipe = run({"question": "What does LoRA freeze?", "mode": "answer"})
    assert steps(events) == [("search", "running"), ("search", "done"), ("rerank", "running"), ("rerank", "done"),
                             ("write", "running"), ("write", "done"), ("check", "done")]
    order = kinds(events)
    assert order[0] == "start" and order[-1] == "done"
    assert order.index("sources") < order.index("answer") < order.index("checks")
    answer = first(events, "answer")
    assert answer["citations"] == [1, 2] and answer["cached"] is False
    assert pipe.calls["search"][0]["n"] == app.POOL  # fetch 20 candidates when reranking


def test_sources_carry_reranker_movement_page_links_and_paper_names():
    events, _ = run({"question": "q", "mode": "answer", "k": 5})
    sources = first(events, "sources")["sources"]
    assert [s["n"] for s in sources] == [1, 2, 3, 4, 5]
    top = sources[0]
    assert top["search_rank"] == 7  # the fake reranker moved the 7th search hit to the top
    assert top["short"] == "LoRA" and top["family"] == "Efficiency" and top["year"] == 2021
    assert top["pdf"] == f"https://arxiv.org/pdf/{LORA}.pdf#page=7"
    assert top["page"] == 7 and top["end_page"] == 8
    assert top["similarity"] == pytest.approx(0.3)
    rerank_done = [e for e in events if e["type"] == "step" and e["id"] == "rerank" and e["state"] == "done"][0]
    assert "from below the top 5" in rerank_done["detail"]


def test_passages_only_never_calls_gemini():
    events, pipe = run({"question": "q", "mode": "search"})
    assert pipe.calls["generate"] == []
    assert "answer" not in kinds(events) and "checks" not in kinds(events)
    assert kinds(events)[-1] == "done"
    assert ("write", "running") not in steps(events)


def test_without_reranker_only_k_passages_are_fetched():
    events, pipe = run({"question": "q", "mode": "answer", "rerank": False, "k": 3})
    assert pipe.calls["search"][0]["n"] == 3 and pipe.calls["rerank"] == 0
    sources = first(events, "sources")["sources"]
    assert [s["search_rank"] for s in sources] == [1, 2, 3]
    assert ("rerank", "running") not in steps(events)


def test_bad_k_and_mode_fall_back_to_defaults():
    events, pipe = run({"question": "q", "mode": "poem", "k": "lots"})
    assert first(events, "start")["mode"] == "answer"
    assert len(first(events, "sources")["sources"]) == app.DEFAULT_K


def test_paper_filter_becomes_a_chroma_where_filter():
    all_ids = [LORA, FLASH, "x"]
    assert app.where_filter([], all_ids) is None
    assert app.where_filter([LORA], all_ids) == {"paper_id": LORA}
    assert app.where_filter([LORA, FLASH], all_ids) == {"paper_id": {"$in": [LORA, FLASH]}}
    assert app.where_filter(all_ids, all_ids) is None  # every paper = no filter
    assert app.where_filter(["not-a-paper"], all_ids) is None
    _, pipe = run({"question": "q", "papers": [LORA, "bogus"]})
    assert pipe.calls["search"][0]["where"] == {"paper_id": LORA}


def test_empty_question_is_explained_without_searching():
    events, pipe = run({"question": "   "})
    assert kinds(events) == ["error", "done"]
    assert events[0]["kind"] == "input" and pipe.calls["search"] == []


# ------------------------------------------------------------------ failures the demo can hit
def test_quota_error_still_shows_the_passages():
    quota = RuntimeError("429 RESOURCE_EXHAUSTED. Quota exceeded for metric generate_content_free_tier_requests")
    events, _ = run({"question": "q", "mode": "answer"}, FakePipeline(gen_error=quota))
    order = kinds(events)
    assert order.index("sources") < order.index("error") and order[-1] == "done"
    err = first(events, "error")
    assert err["kind"] == "quota" and err["step"] == "write"
    assert "passages" in err["message"]
    assert "answer" not in order
    assert ("write", "failed") in steps(events)


def test_errors_are_sorted_into_cases_the_page_explains():
    class MissingAPIKeyError(RuntimeError):
        pass

    assert app.classify(MissingAPIKeyError("no key")) == "key"
    assert app.classify(RuntimeError("503 UNAVAILABLE: high demand")) == "overloaded"
    assert app.classify(RuntimeError("504 DEADLINE_EXCEEDED")) == "overloaded"
    assert app.classify(TimeoutError()) == "overloaded"
    assert app.classify(ValueError("Collection [papers] does not exist")) == "store"
    assert app.classify(ValueError("something else")) == "other"

    events, _ = run({"question": "q"}, FakePipeline(search_error=ValueError("Collection [papers] does not exist")))
    err = first(events, "error")
    assert err["kind"] == "store" and err["step"] == "search" and "vector_store.py build" in err["message"]
    assert "sources" not in kinds(events)


def test_reranker_failure_falls_back_to_search_order():
    events, pipe = run({"question": "q", "k": 3}, FakePipeline(rerank_error=RuntimeError("model crashed")))
    assert first(events, "notice")["message"].startswith("The reranker failed")
    sources = first(events, "sources")
    assert [s["search_rank"] for s in sources["sources"]] == [1, 2, 3]
    assert sources["reranked"] is False  # the page then says "ranked by search", with no move badges
    assert "answer" in kinds(events)


def test_models_run_under_the_lock_but_a_closed_stream_never_leaves_it_held():
    import threading

    lock = threading.Lock()
    held = []

    class Recording(FakePipeline):
        def search(self, question, n, where=None):
            held.append(lock.locked())
            return super().search(question, n, where)

        def generate(self, *args, **kwargs):
            held.append(lock.locked())
            return super().generate(*args, **kwargs)

    list(app.ask_events({"question": "q"}, Recording(), PAPERS, None, lock))
    assert held == [True, True]

    gen = app.ask_events({"question": "q"}, FakePipeline(), PAPERS, None, lock)
    for ev in gen:
        if ev["type"] == "sources":
            break  # the browser went away mid-answer
    gen.close()
    assert lock.acquire(blocking=False)


def test_no_passages_found_is_explained():
    events, pipe = run({"question": "q"}, FakePipeline(hits=[]))
    assert first(events, "error")["kind"] == "empty"
    assert pipe.calls["generate"] == []


# ------------------------------------------------------------------ saved answers
def test_saved_answer_is_reused_without_calling_gemini(tmp_path):
    cache = app.AnswerCache(tmp_path / "answers.json")
    pipe = FakePipeline()
    first_run, _ = run({"question": "What does LoRA freeze?"}, pipe, cache)
    again, _ = run({"question": "  what does LoRA   freeze? "}, pipe, cache)  # same question, other spacing/case
    assert len(pipe.calls["generate"]) == 1
    saved = first(again, "answer")
    assert saved["cached"] is True and saved["text"] == first(first_run, "answer")["text"]
    assert ("write", "cached") in steps(again) and ("search", "running") not in steps(again)
    assert first(again, "sources")["sources"] == first(first_run, "sources")["sources"]
    assert first(again, "checks")["claims"] == 2

    # it survives a restart (a new cache object reading the same file)
    restarted = app.AnswerCache(tmp_path / "answers.json")
    events, _ = run({"question": "What does LoRA freeze?"}, pipe, restarted)
    assert first(events, "answer")["cached"] is True and len(pipe.calls["generate"]) == 1

    # "Write a new one" skips the saved answer
    events, _ = run({"question": "What does LoRA freeze?", "fresh": True}, pipe, cache)
    assert first(events, "answer")["cached"] is False and len(pipe.calls["generate"]) == 2


def test_different_settings_are_saved_separately(tmp_path):
    cache = app.AnswerCache(tmp_path / "answers.json")
    pipe = FakePipeline()
    run({"question": "q", "k": 5}, pipe, cache)
    run({"question": "q", "k": 3}, pipe, cache)
    run({"question": "q", "mode": "memo"}, pipe, cache)
    run({"question": "q", "papers": [LORA]}, pipe, cache)
    assert len(pipe.calls["generate"]) == 4


def test_test_mode_answers_are_never_saved(tmp_path):
    cache = app.AnswerCache(tmp_path / "answers.json")
    pipe = FakePipeline()
    pipe.fake = True
    run({"question": "q"}, pipe, cache)
    run({"question": "q"}, pipe, cache)
    assert len(pipe.calls["generate"]) == 2 and not (tmp_path / "answers.json").exists()


# ------------------------------------------------------------------ memos
def test_memo_revision_sends_the_draft_and_notes():
    events, pipe = run({"question": "q", "mode": "memo", "draft": "## Bottom line\nOld [1].", "notes": "Add numbers."})
    call = pipe.calls["generate"][0]
    assert call == {"mode": "memo", "draft": "## Bottom line\nOld [1].", "notes": "Add numbers.", "n": 5}
    assert first(events, "start")["revision"] is True


def test_answer_mode_ignores_memo_fields():
    _, pipe = run({"question": "q", "mode": "answer", "draft": "x", "notes": "y"})
    assert pipe.calls["generate"][0]["draft"] == "" and pipe.calls["generate"][0]["notes"] == ""


# ------------------------------------------------------------------ the citation check
def test_check_flags_unsupported_sentences_missing_numbers_and_invented_citations():
    sources = [{"text": "LoRA freezes the pretrained model weights and trains low-rank matrices."},
               {"text": "FlashAttention reduces memory reads and writes between GPU memory levels."}]
    text = ("LoRA freezes the pretrained model weights [1]. "
            "Bananas ripen quickly in tropical climates [2]. "
            "It cuts memory use by 95% [1]. "
            "FlashAttention reduces memory reads [9].")
    c = app.check_answer(text, sources)
    assert c["claims"] == 4
    by_text = {s["text"]: s for s in c["sentences"]}
    assert by_text["LoRA freezes the pretrained model weights ."]["supported"] is True
    assert by_text["Bananas ripen quickly in tropical climates ."]["supported"] is False
    assert by_text["It cuts memory use by 95% ."]["numbers_missing"] == ["95%"]
    assert by_text["FlashAttention reduces memory reads ."]["invented"] == [9]
    assert c["invented"] == [9] and c["numbers_missing"] == ["95%"]
    assert c["supported"] < c["claims"]


def test_check_skips_memo_headings_and_no_info_sentences():
    sources = [{"text": "LoRA freezes the pretrained model weights."}]
    memo = ("## Bottom line\nLoRA freezes the pretrained model weights [1].\n\n"
            "## Caveats and open questions\n- The provided sources do not contain this information.")
    c = app.check_answer(memo, sources)
    texts = [s["text"] for s in c["sentences"]]
    assert not any("Bottom line" in t or "Caveats" in t for t in texts)
    assert c["claims"] == 1 and c["supported"] == 1
    assert [s["kind"] for s in c["sentences"]] == ["claim", "no_info"]


def test_cited_sources_keeps_first_use_order_and_drops_bad_numbers():
    assert app.cited_sources("A [2]. B [1, 2]. C [7]. D [3][2].", 3) == [2, 1, 3]


# ------------------------------------------------------------------ test mode, papers, prompts
def test_placeholder_answer_and_memo_quote_passages_with_citations():
    texts = [_hit(1)["text"], _hit(2)["text"], _hit(3)["text"]]
    answer = app.placeholder_text("answer", "What does LoRA freeze?", texts)
    assert answer.startswith("Test mode") and "[1]" in answer and "[3]" in answer
    import memo as memo_prompts
    memo = app.placeholder_text("memo", "What does LoRA freeze?", texts, notes="shorter")
    for section in memo_prompts.SECTIONS:
        assert f"## {section}" in memo
    assert "shorter" in memo


def test_load_papers_reads_the_real_chunk_file():
    papers = app.load_papers()
    assert len(papers) == 10
    assert papers[0]["id"] == "2005.11401" and papers[0]["short"] == "RAG"
    assert all(p["short"] and p["family"] != "Other" and p["pdf"].startswith("https://arxiv.org/pdf/") for p in papers)
    assert sum(p["passages"] for p in papers) == len(__import__("json").loads(app.CHUNKS_PATH.read_text()))
    assert sum(p["pages"] for p in papers) == 218


def test_memo_prompts_take_the_expected_inputs():
    import memo as memo_prompts
    assert set(memo_prompts.MEMO_PROMPT.input_variables) == {"question", "context"}
    assert set(memo_prompts.REVISE_PROMPT.input_variables) == {"question", "context", "draft", "notes"}


# ------------------------------------------------------------------ the real Pipeline, with its models faked
def test_real_pipeline_search_rerank_and_warm_up_with_fake_models(monkeypatch):
    queries = []

    class Collection:
        def count(self):
            return 1106

    class Encoder:
        def encode(self, texts, normalize_embeddings=True):
            return [[0.0]]

    def query(question, k=5, where=None, collection=None):
        queries.append({"k": k, "where": where})
        return [_hit(i) for i in range(1, k + 1)]

    fake_vs = types.SimpleNamespace(get_collection=lambda: Collection(), get_model=lambda: Encoder(), query=query)

    class CrossEncoder:
        def predict(self, pairs):
            return [float(i) for i in range(len(pairs))]  # later candidates score higher

    fake_rr = types.SimpleNamespace(get_cross_encoder=lambda: CrossEncoder())
    monkeypatch.setitem(sys.modules, "vector_store", fake_vs)
    monkeypatch.setitem(sys.modules, "reranker", fake_rr)

    pipe = app.Pipeline()
    pipe.warm_up()
    assert pipe.state["ready"] is True and pipe.state["passages"] == 1106

    hits = pipe.search("q", 20, {"paper_id": LORA})
    assert queries[-1] == {"k": 20, "where": {"paper_id": LORA}}
    assert [h["search_rank"] for h in hits][:3] == [1, 2, 3]
    top = pipe.rerank("q", hits, 5)
    assert [h["search_rank"] for h in top] == [20, 19, 18, 17, 16]
    assert top[0]["rerank_score"] == 19.0


def test_real_pipeline_reports_a_missing_index_during_warm_up(monkeypatch):
    def missing():
        raise ValueError("Collection [papers] does not exist")

    monkeypatch.setitem(sys.modules, "vector_store", types.SimpleNamespace(get_collection=missing))
    monkeypatch.setitem(sys.modules, "reranker", types.SimpleNamespace())
    pipe = app.Pipeline()
    pipe.warm_up()
    assert pipe.state["ready"] is False and pipe.state["kind"] == "store"
    assert "vector_store.py build" in pipe.state["error"]


@pytest.mark.parametrize("mode,draft,notes,expected", [
    ("answer", "", "", "Answer the question using ONLY the sources"),
    ("memo", "", "", "triage memo"),
    ("memo", "Old draft [1].", "Add numbers.", "Reviewer notes"),
])
def test_real_pipeline_formats_each_prompt_for_gemini(monkeypatch, mode, draft, notes, expected):
    pytest.importorskip("tenacity")
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    from config import GeminiConfig

    seen = []

    def fake_llm(prompt_value):
        seen.append(prompt_value.to_string())
        return AIMessage(content="LoRA freezes the weights [1].")

    pipe = app.Pipeline()
    monkeypatch.setattr(pipe, "_gemini", lambda: (RunnableLambda(fake_llm), GeminiConfig(api_key="test")))
    text = pipe.generate(mode, "What does LoRA freeze?", [_hit(1), _hit(2)], draft=draft, notes=notes)
    assert text == "LoRA freezes the weights [1]."
    prompt = seen[0]
    assert expected in prompt
    assert "[1] LoRA: Low-Rank Adaptation of Large Language Models (2106.09685, pp.1-2)" in prompt
    assert "[2] LoRA" in prompt
    if notes:
        assert "Old draft [1]." in prompt and "Add numbers." in prompt


def test_fake_pipeline_generate_needs_no_gemini():
    pipe = app.Pipeline(fake=True)
    assert pipe.model_label == "test mode (no Gemini)"
    assert "[1]" in pipe.generate("answer", "What does LoRA freeze?", [_hit(1), _hit(2)])


# ------------------------------------------------------------------ the HTTP layer
def test_http_endpoints_serve_the_page_info_and_event_stream():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(app.create_app(FakePipeline(), PAPERS))
    page = client.get("/")
    assert page.status_code == 200 and "Zayi Research Desk" in page.text
    assert client.get("/ui/app.js").status_code == 200
    info = client.get("/api/info").json()
    assert info["passages"] == 9 and info["examples"] and info["papers"][0]["short"] == "LoRA"
    assert client.get("/api/status").json()["ready"] is True
    res = client.post("/api/ask", json={"question": "What does LoRA freeze?", "mode": "search"})
    assert res.headers["content-type"].startswith("text/event-stream")
    lines = [ln for ln in res.text.splitlines() if ln.startswith("data: ")]
    assert lines[0].startswith('data: {"type": "start"') and lines[-1].startswith('data: {"type": "done"')
    bad = client.post("/api/ask", content=b"not json", headers={"Content-Type": "application/json"})
    assert '"kind": "input"' in bad.text
