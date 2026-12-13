"""Retrieval metrics for the final pipeline: semantic chunks + bge-reranker-base.

Runs the pipeline's own retrieval path (rag_chain.ChromaRetriever: the 20 closest chunks by
bge-small similarity, reranked by the cross-encoder, best 5 kept) on the 30 retrieval questions
(eval/qa_pairs.json), and scores it with the same rule as eval/evaluate_retrieval.py: a chunk is
correct when it comes from the right paper and contains one of the question's evidence phrases.

    python eval/evaluate_reranked_retrieval.py

Needs the Chroma store (python src/vector_store.py build). Makes no Gemini calls; takes a few
minutes on a laptop CPU because the reranker reads 20 passages per question.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "eval")]

from evaluate_retrieval import is_correct  # noqa: E402  (same correctness rule)
from rag_chain import ChromaRetriever  # noqa: E402  (the pipeline's retrieval path)
from reranker import CrossEncoderReranker  # noqa: E402


def main():
    qa_pairs = json.loads((ROOT / "eval" / "qa_pairs.json").read_text(encoding="utf-8"))
    retriever = ChromaRetriever(k=5, fetch_k=20, reranker=CrossEncoderReranker())

    ranks, paper_hits = [], 0
    for i, qa in enumerate(qa_pairs, 1):
        docs = retriever.invoke(qa["question"])
        rank = next((r for r, d in enumerate(docs, 1) if is_correct(d.page_content, d.metadata, qa)), None)
        paper = any(d.metadata["paper_id"] == qa["paper_id"] for d in docs)
        ranks.append(rank)
        paper_hits += paper
        print(f"{i:2d}/{len(qa_pairs)}  exact passage rank: {rank or 'not in top 5'}   "
              f"right paper in top 5: {'yes' if paper else 'no'}")

    n = len(qa_pairs)
    found = [r for r in ranks if r]
    print(f"\nSemantic chunks + bge-reranker-base, {n} questions:")
    print(f"  hit@1        {sum(r == 1 for r in found) / n:.2f}")
    print(f"  hit@3        {sum(r <= 3 for r in found) / n:.2f}")
    print(f"  hit@5        {len(found) / n:.2f}")
    print(f"  MRR          {sum(1 / r for r in found) / n:.2f}")
    print(f"  paper hit@5  {paper_hits / n:.2f}")


if __name__ == "__main__":
    main()
