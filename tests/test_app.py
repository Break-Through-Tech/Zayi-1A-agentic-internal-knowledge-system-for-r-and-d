"""Tests for the web app backend (app.py).

Nothing here needs the Chroma store, the embedding or reranker models, an API key, Gemini
quota or the internet: the pipeline (or the modules it imports) is replaced with fakes.

Run from the repo root:
    pytest -v tests/test_app.py
"""
import json
import sys
import threading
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
ANSWER = "LoRA freezes the pretrained model weights [1]. It injects trainable rank decomposition matrices [2]."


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

    def __init__(self, hits=None, answer=ANSWER, gen_error=None, search_error=None, rerank_error=None,
                 match=0.9, cut_after=None):
        self.hits = hits if hits is not None else [_hit(i) for i in range(1, 8)]
        self.answer = answer
        self.gen_error, self.search_error, self.rerank_error = gen_error, search_error, rerank_error
        self.match = match
        self.cut_after = cut_after  # stop streaming with an error after this many pieces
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
        return [{**h, "rerank_score": 1.0, "match": self.match} for h in list(reversed(hits))[:k]]  # last first

    def generate_stream(self, mode, question, hits, draft="", notes=""):
        self.calls["generate"].append({"mode": mode, "draft": draft, "notes": notes, "n": len(hits)})
        if self.gen_error:
            raise self.gen_error
        for i, piece in enumerate(app._pieces(self.answer, 3)):
            if self.cut_after is not None and i == self.cut_after:
                raise RuntimeError("503 UNAVAILABLE")
            yield piece


def run(req, pipeline=None, cache=None, usage=None):
    pipeline = pipeline or FakePipeline()
    return list(app.ask_events(req, pipeline, PAPERS, cache, usage=usage)), pipeline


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
                             ("cover", "done"), ("write", "running"), ("write", "done"), ("check", "done")]
    order = kinds(events)
    assert order[0] == "start" and order[-1] == "done"
    assert order.index("sources") < order.index("coverage") < order.index("delta") < order.index("answer") < order.index("checks")
    answer = first(events, "answer")
    assert answer["citations"] == [1, 2] and answer["cached"] is False
    assert pipe.calls["search"][0]["n"] == app.POOL  # fetch 20 candidates when reranking


def test_the_answer_streams_in_pieces_that_add_up_to_the_whole_text():
    events, _ = run({"question": "q"})
    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert len(deltas) > 3
    assert "".join(deltas).strip() == first(events, "answer")["text"] == ANSWER


def test_sources_carry_reranker_movement_match_page_links_and_paper_names():
    events, _ = run({"question": "q", "mode": "answer", "k": 5})
    sources = first(events, "sources")["sources"]
    assert [s["n"] for s in sources] == [1, 2, 3, 4, 5]
    top = sources[0]
    assert top["search_rank"] == 7  # the fake reranker moved the 7th search hit to the top
    assert top["short"] == "LoRA" and top["family"] == "Efficiency" and top["year"] == 2021 and top["pages"] == 26
    assert top["pdf"] == f"https://arxiv.org/pdf/{LORA}.pdf#page=7"
    assert top["page"] == 7 and top["end_page"] == 8
    assert top["similarity"] == pytest.approx(0.3)
    assert top["match"] == 0.9
    rerank_done = [e for e in events if e["type"] == "step" and e["id"] == "rerank" and e["state"] == "done"][0]
    assert "from below the top 5" in rerank_done["detail"]


def test_passages_only_never_calls_gemini():
    events, pipe = run({"question": "q", "mode": "search"})
    assert pipe.calls["generate"] == []
    assert "answer" not in kinds(events) and "checks" not in kinds(events)
    assert first(events, "coverage")["level"] == "strong"  # still says how well the passages match
    assert kinds(events)[-1] == "done"
    assert ("write", "running") not in steps(events) and ("cover", "done") not in steps(events)


def test_without_reranker_only_k_passages_are_fetched_and_coverage_is_not_judged():
    events, pipe = run({"question": "q", "mode": "answer", "rerank": False, "k": 3})
    assert pipe.calls["search"][0]["n"] == 3 and pipe.calls["rerank"] == 0
    sources = first(events, "sources")["sources"]
    assert [s["search_rank"] for s in sources] == [1, 2, 3]
    assert ("rerank", "running") not in steps(events) and "coverage" not in kinds(events)
    assert "answer" in kinds(events)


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


# ------------------------------------------------------------------ "the papers don't cover this"
def test_no_good_match_stops_before_gemini_and_says_why():
    events, pipe = run({"question": "What is a good recipe for sourdough bread?"}, FakePipeline(match=0.001))
    assert pipe.calls["generate"] == []
    gate = first(events, "gate")
    assert "None of the 2 papers seems to cover this question" in gate["message"]
    assert "under 1%" in gate["message"] and "didn't spend a Gemini request" in gate["message"]
    assert first(events, "coverage") == {"type": "coverage", "level": "none", "top": 0.001}
    assert "answer" not in kinds(events) and kinds(events)[-1] == "done"
    cover = [e for e in events if e["type"] == "step" and e["id"] == "cover"][0]
    assert cover["detail"].startswith("No good match")


def test_ask_anyway_skips_the_coverage_stop():
    events, pipe = run({"question": "q", "force": True}, FakePipeline(match=0.001))
    assert len(pipe.calls["generate"]) == 1 and "gate" not in kinds(events) and "answer" in kinds(events)


def test_a_scoped_search_names_the_paper_when_nothing_matches():
    events, _ = run({"question": "q", "papers": [LORA]}, FakePipeline(match=0.0))
    assert first(events, "gate")["message"].startswith("LoRA doesn't seem to cover this question")


def test_partial_matches_still_get_an_answer():
    events, pipe = run({"question": "q"}, FakePipeline(match=0.2))
    assert first(events, "coverage")["level"] == "partial" and len(pipe.calls["generate"]) == 1


def test_reranker_scores_become_0_to_1_matches():
    assert app.to_probabilities([0.2, 0.9]) == [0.2, 0.9]  # already sigmoid scores
    logits = app.to_probabilities([-8.0, 0.0, 6.0])  # raw logits from another library version
    assert logits[0] < 0.001 and logits[1] == pytest.approx(0.5) and logits[2] > 0.99
    assert app.coverage_of([{"match": 0.7}, {"match": 0.1}]) == ("strong", 0.7)
    assert app.coverage_of([{"match": None}]) == (None, None)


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


def test_an_answer_cut_off_mid_stream_is_reported_and_not_saved(tmp_path):
    cache = app.AnswerCache(tmp_path / "answers.json")
    events, _ = run({"question": "q"}, FakePipeline(cut_after=2), cache)
    assert "delta" in kinds(events) and "answer" not in kinds(events)
    assert first(events, "error")["kind"] == "overloaded" and ("write", "failed") in steps(events)
    assert not (tmp_path / "answers.json").exists()


def test_an_empty_answer_is_explained():
    events, _ = run({"question": "q"}, FakePipeline(answer="   "))
    assert first(events, "error")["kind"] == "blank" and "answer" not in kinds(events)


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


def test_local_models_run_under_the_lock_and_a_closed_stream_never_leaves_it_held():
    lock = threading.Lock()
    held = []

    class Recording(FakePipeline):
        def search(self, question, n, where=None):
            held.append(("search", lock.locked()))
            return super().search(question, n, where)

        def rerank(self, question, hits, k):
            held.append(("rerank", lock.locked()))
            return super().rerank(question, hits, k)

        def generate_stream(self, *args, **kwargs):
            held.append(("write", lock.locked()))
            yield from super().generate_stream(*args, **kwargs)

    list(app.ask_events({"question": "q"}, Recording(), PAPERS, None, lock))
    assert held == [("search", True), ("rerank", True), ("write", False)]  # Gemini doesn't need the lock

    gen = app.ask_events({"question": "q"}, FakePipeline(), PAPERS, None, lock)
    for ev in gen:
        if ev["type"] == "delta":
            break  # the browser went away mid-answer
    gen.close()
    assert lock.acquire(blocking=False)


def test_no_passages_found_is_explained():
    events, pipe = run({"question": "q"}, FakePipeline(hits=[]))
    assert first(events, "error")["kind"] == "empty"
    assert pipe.calls["generate"] == []


# ------------------------------------------------------------------ saved answers and the daily count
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
    assert first(again, "coverage")["level"] == "strong"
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
    run({"question": "q", "draft": ANSWER, "notes": "Fix it."}, pipe, cache)
    assert len(pipe.calls["generate"]) == 5


def test_test_mode_answers_are_never_saved_or_counted(tmp_path):
    cache = app.AnswerCache(tmp_path / "answers.json")
    usage = app.Usage(tmp_path / "usage.json")
    pipe = FakePipeline()
    pipe.fake = True
    run({"question": "q"}, pipe, cache, usage)
    run({"question": "q"}, pipe, cache, usage)
    assert len(pipe.calls["generate"]) == 2 and not (tmp_path / "answers.json").exists()
    assert usage.today() == 0


def test_gemini_requests_are_counted_per_pacific_day(tmp_path):
    day = ["2026-12-11"]
    usage = app.Usage(tmp_path / "usage.json", today=lambda: day[0])
    run({"question": "q"}, FakePipeline(), None, usage)
    run({"question": "q2"}, FakePipeline(), None, usage)
    run({"question": "q3", "mode": "search"}, FakePipeline(), None, usage)  # no Gemini request
    run({"question": "q4"}, FakePipeline(match=0.0), None, usage)  # stopped before Gemini
    assert usage.today() == 2
    assert app.Usage(tmp_path / "usage.json", today=lambda: day[0]).today() == 2  # saved to disk
    day[0] = "2026-12-12"
    assert usage.today() == 0  # the free tier resets every day


# ------------------------------------------------------------------ memos and fixes
def test_memo_revision_sends_the_draft_and_notes():
    events, pipe = run({"question": "q", "mode": "memo", "draft": "## Bottom line\nOld [1].", "notes": "Add numbers."})
    call = pipe.calls["generate"][0]
    assert call == {"mode": "memo", "draft": "## Bottom line\nOld [1].", "notes": "Add numbers.", "n": 5}
    assert first(events, "start")["revision"] is True


def test_fixing_an_answer_sends_the_previous_answer_and_the_flags():
    events, pipe = run({"question": "q", "mode": "answer", "draft": ANSWER, "notes": "Sentence 2 is unsupported."})
    assert pipe.calls["generate"][0]["draft"] == ANSWER and pipe.calls["generate"][0]["notes"].startswith("Sentence 2")
    assert first(events, "start")["revision"] is True


def test_notes_without_a_draft_are_ignored():
    events, pipe = run({"question": "q", "mode": "answer", "notes": "y"})
    assert pipe.calls["generate"][0]["notes"] == "" and first(events, "start")["revision"] is False


def test_memo_structure_check_needs_every_section_cited_or_marked_not_covered():
    sources = [{"text": "LoRA freezes the pretrained weights and adds trainable low-rank matrices."}]
    memo = ("## Bottom line\nLoRA freezes the weights [1].\n\n## How it works\n- It adds low-rank matrices [1].\n\n"
            "## Evidence\nNot covered by the sources.\n\n## Limitations\n- Batching is harder.\n")
    m = app.check_answer(memo, sources, "memo")["memo"]
    by = {s["name"]: s for s in m["sections"]}
    assert by["Bottom line"]["cited"] and by["How it works"]["cited"]
    assert by["Evidence"]["not_covered"] and not by["Evidence"]["cited"]
    assert by["Limitations"]["present"] and not by["Limitations"]["cited"] and not by["Limitations"]["not_covered"]
    assert not by["Next step"]["present"]
    assert m["all_present"] is False and m["all_cited_or_marked"] is False

    full = memo.replace("Batching is harder.", "Batching is harder [1].") + "\n## Next step\nRead section 4 [1].\n"
    m = app.check_answer(full, sources, "memo")["memo"]
    assert m["all_present"] and m["all_cited_or_marked"]
    assert "memo" not in app.check_answer(full, sources)  # answers don't get the section check

    bold = full.replace("## Bottom line", "**Bottom line**").replace("## Evidence", "**Evidence:**")
    c = app.check_answer(bold, sources, "memo")
    assert c["memo"]["all_present"] and not any("Bottom line" in x["text"] for x in c["sentences"])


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


def test_check_skips_memo_headings_and_not_covered_sentences():
    sources = [{"text": "LoRA freezes the pretrained model weights."}]
    memo = ("## Bottom line\nLoRA freezes the pretrained model weights [1].\n\n"
            "## Evidence\nNot covered by the sources.\n\n"
            "## Limitations\n- The provided sources do not contain this information.")
    c = app.check_answer(memo, sources, "memo")
    texts = [s["text"] for s in c["sentences"]]
    assert not any("Bottom line" in t or "Evidence" in t for t in texts)
    assert c["claims"] == 1 and c["supported"] == 1
    assert [s["kind"] for s in c["sentences"]] == ["claim", "no_info", "no_info"]


def test_cited_sources_keeps_first_use_order_and_drops_bad_numbers():
    assert app.cited_sources("A [2]. B [1, 2]. C [7]. D [3][2].", 3) == [2, 1, 3]


# ------------------------------------------------------------------ test mode, papers, prompts
def test_placeholder_answer_and_memo_quote_passages_with_citations():
    import app_prompts

    texts = [_hit(1)["text"], _hit(2)["text"], _hit(3)["text"]]
    answer = app.placeholder_text("answer", "What does LoRA freeze?", texts)
    assert answer.startswith("Test mode") and "[1]" in answer and "[3]" in answer
    memo = app.placeholder_text("memo", "What does LoRA freeze?", texts, notes="shorter")
    for section in app_prompts.SECTIONS:
        assert f"## {section}" in memo
    assert "shorter" in memo
    m = app.check_answer(memo, [{"text": t} for t in texts], "memo")["memo"]
    assert m["all_present"] and m["all_cited_or_marked"]


def test_load_papers_reads_the_real_chunk_file():
    papers = app.load_papers()
    assert len(papers) == 10
    assert papers[0]["id"] == "2005.11401" and papers[0]["short"] == "RAG"
    assert all(p["short"] and p["family"] != "Other" and p["pdf"].startswith("https://arxiv.org/pdf/") for p in papers)
    assert sum(p["passages"] for p in papers) == len(json.loads(app.CHUNKS_PATH.read_text()))
    assert sum(p["pages"] for p in papers) == 218


def test_app_prompts_take_the_expected_inputs():
    import app_prompts

    assert set(app_prompts.MEMO_PROMPT.input_variables) == {"question", "context"}
    assert set(app_prompts.MEMO_REVISE_PROMPT.input_variables) == {"question", "context", "draft", "notes"}
    assert set(app_prompts.ANSWER_REVISE_PROMPT.input_variables) == {"question", "context", "draft", "notes"}
    assert app_prompts.NOT_COVERED in app_prompts.MEMO_SYSTEM
    assert len(app_prompts.SECTIONS) == 5


def test_related_questions_come_from_the_test_sets():
    related = app.related_questions()
    assert len(related) >= 40 and all(r["paper_id"] and r["question"] for r in related)
    assert len({r["question"] for r in related}) == len(related)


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
            return [i / 20 for i in range(len(pairs))]  # later candidates score higher (0-1, like a sigmoid)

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
    assert top[0]["rerank_score"] == 0.95 and top[0]["match"] == 0.95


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
    ("answer", "Old answer [1].", "Sentence 1 is unsupported.", "A reviewer checked the previous answer"),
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
    streamed = "".join(pipe.generate_stream(mode, "What does LoRA freeze?", [_hit(1), _hit(2)], draft=draft, notes=notes))
    assert streamed == text
    prompt = seen[0]
    assert expected in prompt
    assert "[1] LoRA: Low-Rank Adaptation of Large Language Models (2106.09685, pp.1-2)" in prompt
    assert "[2] LoRA" in prompt
    if notes:
        assert draft in prompt and notes in prompt


def test_streaming_retries_until_the_first_words_arrive(monkeypatch):
    pytest.importorskip("tenacity")
    from config import GeminiConfig

    attempts = []

    class Flaky:
        def stream(self, inputs):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("503 UNAVAILABLE") from TimeoutError()  # retryable (a timeout underneath)
            yield from ["LoRA ", "freezes ", "weights [1]."]

    cfg = GeminiConfig(api_key="test", max_attempts=3, wait_min=0, wait_max=0, wait_multiplier=0)
    pipe = app.Pipeline()
    monkeypatch.setattr(pipe, "_chain", lambda *a, **k: (Flaky(), {}, cfg))
    assert "".join(pipe.generate_stream("answer", "q", [_hit(1)])) == "LoRA freezes weights [1]."
    assert len(attempts) == 2


def test_streaming_can_be_turned_off(monkeypatch):
    pipe = app.Pipeline()
    monkeypatch.setenv("ZAYI_STREAM", "0")
    monkeypatch.setattr(pipe, "generate", lambda *a, **k: "Whole answer [1].")
    assert list(pipe.generate_stream("answer", "q", [_hit(1)])) == ["Whole answer [1]."]


def test_fake_pipeline_needs_no_gemini():
    pipe = app.Pipeline(fake=True, fake_delay=0)
    assert pipe.model_label == "test mode (no Gemini)"
    assert "[1]" in pipe.generate("answer", "What does LoRA freeze?", [_hit(1), _hit(2)])
    pieces = list(pipe.generate_stream("answer", "What does LoRA freeze?", [_hit(1), _hit(2)]))
    assert len(pieces) > 1 and "".join(pieces).startswith("Test mode")


# ------------------------------------------------------------------ the papers' PDFs
PDF = b"%PDF-1.7 " + b"x" * 2000


def test_paper_store_downloads_once_and_reuses_the_file(tmp_path):
    fetched = []

    def fetch(url):
        fetched.append(url)
        return PDF

    store = app.PaperStore(PAPERS, folder=tmp_path / "papers", local=tmp_path / "none", fetch=fetch)
    path = store.get(LORA)
    assert path.read_bytes() == PDF and fetched == [f"https://arxiv.org/pdf/{LORA}.pdf"]
    assert store.get(LORA) == path and len(fetched) == 1
    with pytest.raises(KeyError):
        store.get("../../etc/passwd")


def test_paper_store_prefers_the_teams_own_copy_and_rejects_non_pdfs(tmp_path):
    local = tmp_path / "data_papers"
    local.mkdir()
    (local / f"{FLASH}.pdf").write_bytes(PDF)
    store = app.PaperStore(PAPERS, folder=tmp_path / "papers", local=local, fetch=lambda url: b"<html>blocked</html>")
    assert store.get(FLASH) == local / f"{FLASH}.pdf"
    with pytest.raises(ValueError):
        store.get(LORA)
    assert not (tmp_path / "papers" / f"{LORA}.pdf").exists()


# ------------------------------------------------------------------ evaluation results
def _row(qid, pid, hit=True, cited=True, no_info=False, answer="LoRA freezes the weights [1].", error=None):
    return {"id": qid, "paper_id": pid, "question": f"Question {qid}?", "paper_hit": hit, "paper_rank": 1 if hit else None,
            "cited_paper": cited, "has_citation": cited, "said_no_info": no_info, "keyword_coverage": 0.5,
            "cited_papers": [pid] if cited else [], "error": error, "answer": answer,
            "sources": [{"rank": 1, "id": f"{pid}_0001", "paper_id": pid, "title": "LoRA", "page_number": 4,
                         "end_page": 4, "text": "LoRA freezes the pretrained weights."}]}


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_results_view_reads_every_saved_run(tmp_path):
    _write(tmp_path / "baseline_old_prompt.jsonl", [_row("gt01", LORA, cited=False), _row("gt02", LORA, hit=False, cited=False)])
    _write(tmp_path / "final_pipeline.jsonl", [_row("gt01", LORA, error="429"), _row("gt01", LORA), _row("gt02", LORA)])
    _write(tmp_path / "qa_run_fake.jsonl", [_row("gt01", LORA)])  # dry runs are left out
    runs = app.load_runs(tmp_path)
    assert [r["name"] for r in runs] == ["baseline_old_prompt", "final_pipeline"]
    assert [r["label"] for r in runs] == ["Baseline", "Final pipeline"]
    assert len(runs[1]["rows"]) == 2  # the retry that worked replaced the failed try

    view = app.eval_overview(runs, PAPERS)
    base, final = view["runs"]
    assert base["metrics"]["paper_hit"] == 0.5 and base["metrics"]["cited_paper"] == 0.0
    assert final["metrics"]["paper_hit"] == 1.0 and final["metrics"]["cited_paper"] == 1.0 and final["errors"] == 0
    assert view["total"] == 40
    q1 = view["questions"][0]
    # the question's text and paper come from data/ground_truth_qa.json (gt01 is about RAG)
    assert q1["id"] == "gt01" and q1["paper_id"] == "2005.11401" and q1["question"].startswith("What is the parameter count")
    assert q1["results"]["baseline_old_prompt"]["cited_paper"] is False and q1["results"]["final_pipeline"]["cited_paper"]

    detail = app.eval_question("gt01", runs, PAPERS)
    assert detail["ground_truth"] and detail["keywords"]
    assert [r["label"] for r in detail["runs"]] == ["Baseline", "Final pipeline"]
    src = detail["runs"][1]["sources"][0]
    assert src["short"] == "LoRA" and src["page"] == 4 and src["pdf"].endswith("#page=4")
    assert detail["runs"][1]["checks"]["claims"] == 1
    assert app.eval_question("nope", runs, PAPERS) is None


def test_results_view_handles_runs_saved_without_passages(tmp_path):
    row = _row("gt03", LORA)
    del row["sources"]
    _write(tmp_path / "qa_run.jsonl", [row])
    runs = app.load_runs(tmp_path)
    detail = app.eval_question("gt03", runs, PAPERS)
    assert detail["runs"][0]["sources"] == [] and detail["runs"][0]["checks"] is None
    assert app.load_runs(tmp_path / "missing") == []


# ------------------------------------------------------------------ the HTTP layer
def _client(tmp_path, pipeline=None, fetch=None):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    store = app.PaperStore(PAPERS, folder=tmp_path / "papers", local=tmp_path / "none", fetch=fetch or (lambda url: PDF))
    usage = app.Usage(tmp_path / "usage.json")
    return TestClient(app.create_app(pipeline or FakePipeline(), PAPERS, None, None, usage, store, tmp_path / "results"))


def test_http_endpoints_serve_the_page_info_and_event_stream(tmp_path):
    client = _client(tmp_path)
    page = client.get("/")
    assert page.status_code == 200 and "<title>Zayi 1A Research Desk</title>" in page.text
    # the credits: Ivan for the interface, then the whole team and the image credit
    for name in ("Ivan Ng", "github.com/cybercommits", "Nivedha Aravindmali", "Tanish Gupta", "Godwin Idowu",
                 "Jose Ambrosio", "NASA, ESA, CSA, STScI"):
        assert name in page.text
    assert client.get("/ui/img/pillars-webb.webp").status_code == 200
    assert client.get("/ui/js/sky.js").status_code == 200 and client.get("/ui/js/map.js").status_code == 200
    assert client.get("/ui/js/main.js").status_code == 200
    module = client.get("/ui/vendor/pdfjs/pdf.min.mjs")
    assert module.status_code == 200 and "javascript" in module.headers["content-type"]
    info = client.get("/api/info").json()
    assert info["passages"] == 9 and info["examples"] and info["memo_examples"] and info["papers"][0]["short"] == "LoRA"
    assert info["sections"][0] == "Bottom line" and info["related"]
    status = client.get("/api/status").json()
    assert status["ready"] is True and status["gemini_today"] == 0
    res = client.post("/api/ask", json={"question": "What does LoRA freeze?", "mode": "search"})
    assert res.headers["content-type"].startswith("text/event-stream")
    lines = [ln for ln in res.text.splitlines() if ln.startswith("data: ")]
    assert lines[0].startswith('data: {"type": "start"') and lines[-1].startswith('data: {"type": "done"')
    bad = client.post("/api/ask", content=b"not json", headers={"Content-Type": "application/json"})
    assert '"kind": "input"' in bad.text
    client.post("/api/ask", json={"question": "What does LoRA freeze?"})
    assert client.get("/api/status").json()["gemini_today"] == 1


def test_http_check_rechecks_edited_text(tmp_path):
    client = _client(tmp_path)
    body = {"text": "## Bottom line\nLoRA freezes the pretrained model weights [1].", "mode": "memo",
            "sources": [{"text": "LoRA freezes the pretrained model weights."}]}
    c = client.post("/api/check", json=body).json()
    assert c["claims"] == 1 and c["supported"] == 1 and c["memo"]["sections"][0]["cited"] is True
    assert client.post("/api/check", content=b"[]", headers={"Content-Type": "application/json"}).json()["claims"] == 0


def test_http_pdf_endpoint(tmp_path):
    client = _client(tmp_path)
    res = client.get(f"/api/pdf/{LORA}")
    assert res.status_code == 200 and res.headers["content-type"] == "application/pdf" and res.content == PDF
    assert client.get("/api/pdf/nonsense").status_code == 404

    def offline(url):
        raise OSError("no internet")

    res = _client(tmp_path / "other", fetch=offline).get(f"/api/pdf/{FLASH}")
    assert res.status_code == 502 and "arXiv" in res.json()["error"]


def test_http_eval_endpoints(tmp_path):
    (tmp_path / "results").mkdir()
    _write(tmp_path / "results" / "final_pipeline.jsonl", [_row("gt01", LORA)])
    client = _client(tmp_path)
    view = client.get("/api/eval").json()
    assert view["runs"][0]["label"] == "Final pipeline" and view["questions"][0]["id"] == "gt01"
    assert client.get("/api/eval/gt01").json()["runs"][0]["checks"]["claims"] == 1
    assert client.get("/api/eval/gt99").status_code == 404
