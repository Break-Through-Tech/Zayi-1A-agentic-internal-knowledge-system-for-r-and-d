"""Regenerates the README figures in docs/figures/ (no API calls, no models).

    python docs/make_figures.py

EDA figures are computed from the data files. The results figures use the numbers in
eval/answer_eval_report.md and eval/semantic_chunking_report.md (the per-question result
files in eval/results/ are not committed, so the totals are copied here with their source).
"""
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"

INK = "#1B2733"       # titles and labels
MUTED = "#5B6875"     # secondary text
GRID = "#E3E7EB"
BLUE = "#257DE0"      # main series / final pipeline
TEAL = "#00B894"      # second series
GREY = "#9AA5B1"      # baseline
BAND = "#EAF2FC"      # highlighted range

SHORT_NAMES = {
    "2005.11401": "RAG", "2312.10997": "RAG survey", "2310.11511": "Self-RAG", "2401.15884": "CRAG",
    "2210.03629": "ReAct", "2307.03172": "Lost in the Middle", "2309.15217": "RAGAS", "2106.09685": "LoRA",
    "2205.14135": "FlashAttention", "2004.04906": "DPR",
}


def style(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#C9D1D9")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(fig, text, sub=None):
    fig.suptitle(text, x=0.02, y=0.97, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    if sub:
        fig.text(0.02, 0.895, sub, ha="left", fontsize=9.5, color=MUTED)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def corpus_size():
    rows = list(csv.DictReader(open(ROOT / "data" / "paper_profile_summary.csv", encoding="utf-8")))
    rows.sort(key=lambda r: int(r["word_count"]))
    names = [SHORT_NAMES[r["id"]] for r in rows]
    words = [int(r["word_count"]) for r in rows]
    pages = [int(r["total_pages"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.4))
    fig.subplots_adjust(left=0.18, right=0.97, top=0.84, bottom=0.11)
    ax.barh(names, words, color=BLUE, height=0.62)
    for y, (w, p) in enumerate(zip(words, pages)):
        ax.text(w + 250, y, f"{w:,} words · {p} pages", va="center", fontsize=8.5, color=INK)
    style(ax)
    ax.set_xlim(0, 22500)
    ax.xaxis.set_major_locator(MultipleLocator(5000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0"))
    ax.set_xlabel("Words per paper", color=MUTED, fontsize=9)
    ax.tick_params(axis="y", colors=INK, labelsize=9.5, length=0)
    title(fig, f"Corpus size per paper: {len(rows)} papers, {sum(pages)} pages, {sum(words):,} words",
          "Source: data/paper_profile_summary.csv")
    save(fig, "eda_corpus_size.png")


def chunk_lengths():
    chunks = json.load(open(ROOT / "data" / "chunks.json", encoding="utf-8"))
    lengths = [len(c["page_content"]) for c in chunks]
    mean = statistics.mean(lengths)
    in_band = sum(500 <= n <= 1500 for n in lengths)
    short = sum(n < 500 for n in lengths)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.13)
    ax.axvspan(500, 1500, color=BAND, zorder=0)
    ax.hist(lengths, bins=range(0, 1501, 50), color=BLUE, edgecolor="white", linewidth=0.8, zorder=2)
    ax.axvline(mean, color=INK, linestyle="--", linewidth=1.1, zorder=3)
    style(ax, grid_axis="y")
    ax.set_xlim(0, 1520)
    ax.set_xlabel("Chunk length (characters)", color=MUTED, fontsize=9)
    ax.set_ylabel("Number of chunks", color=MUTED, fontsize=9)
    top = ax.get_ylim()[1]
    ax.text(mean + 20, top * 0.93, f"mean {mean:,.0f} characters", fontsize=8.5, color=INK)
    ax.text(1490, top * 0.80, f"{in_band:,} chunks ({in_band / len(lengths):.0%})\nin the 500–1,500 target range",
            ha="right", fontsize=8.5, color=INK)
    ax.text(20, top * 0.62, f"{short} shorter chunks, mostly pieces\nof longer chunks split to stay\nunder 1,500 characters",
            fontsize=8.5, color=MUTED)
    title(fig, f"Semantic chunk lengths: {len(lengths):,} chunks",
          "Source: data/chunks.json (src/semantic_chunking.py: no cut before 500 characters, max 1,500)")
    save(fig, "eda_chunk_lengths.png")


def answer_results():
    # eval/answer_eval_report.md: 40 ground-truth questions, gemini-3.6-flash, k = 5
    rows = [  # (measure, first pipeline, final pipeline), counts out of 40
        ("Right paper among the 5 passages", 39, 39),
        ("Answer cites the right paper", 34, 38),
        ("Answer includes a citation", 35, 39),
        ('Didn\'t wrongly say "not covered"', 34, 39),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    fig.subplots_adjust(left=0.34, right=0.95, top=0.82, bottom=0.27)
    for y, (_, before, after) in enumerate(rows):
        ax.plot([before, after], [y, y], color="#C9D1D9", linewidth=2.2, zorder=1)
        ax.scatter([before], [y], s=70, color=GREY, zorder=2, edgecolor="white", linewidth=1.5)
        ax.scatter([after], [y], s=80, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5)
        if before == after:
            ax.text(after + 0.35, y, f"{after} (no change)", va="center", fontsize=9, color=INK)
        else:
            ax.text(before - 0.35, y, str(before), va="center", ha="right", fontsize=9, color=MUTED)
            ax.text(after + 0.35, y, str(after), va="center", fontsize=9, color=INK, fontweight="bold")
    style(ax)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", colors=INK, labelsize=9.5, length=0)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(30, 41.5)
    ax.set_xticks(range(30, 41, 2))
    ax.set_xlabel("Questions out of 40", color=MUTED, fontsize=9)
    ax.scatter([], [], s=60, color=GREY, label="First pipeline (recursive chunks, no reranker, first prompt)")
    ax.scatter([], [], s=60, color=BLUE, label="Final pipeline (semantic chunks, reranker, revised prompt)")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1, frameon=False, fontsize=8.5,
               labelcolor=INK, handletextpad=0.3)
    title(fig, "Answers on 40 ground-truth questions, first vs. final pipeline",
          "Same model (gemini-3.6-flash) and 5 passages per answer. Source: eval/answer_eval_report.md")
    save(fig, "results_answers.png")


def retrieval_results():
    # eval/semantic_chunking_report.md and eval/evaluate_reranked_retrieval.py: 30 questions with evidence quotes
    configs = ["Recursive chunks\n(baseline)", "Semantic chunks", "Semantic chunks\n+ reranker (final)"]
    first = [10, 20, 33]
    top5 = [57, 60, 63]
    fig, ax = plt.subplots(figsize=(8, 4.1))
    fig.subplots_adjust(left=0.2, right=0.96, top=0.82, bottom=0.25)
    h = 0.36
    ys = range(len(configs))
    ax.barh([y - h / 2 for y in ys], first, height=h, color=BLUE, label="Exact passage ranked first (hit@1)")
    ax.barh([y + h / 2 for y in ys], top5, height=h, color=TEAL, label="Exact passage in the top 5 (hit@5)")
    for y, (a, b) in enumerate(zip(first, top5)):
        ax.text(a + 0.8, y - h / 2, f"{a}%", va="center", fontsize=9, color=INK, fontweight="bold")
        ax.text(b + 0.8, y + h / 2, f"{b}%", va="center", fontsize=9, color=INK)
    style(ax)
    ax.set_yticks(list(ys), configs)
    ax.tick_params(axis="y", colors=INK, labelsize=9.5, length=0)
    ax.set_ylim(len(configs) - 0.45, -0.55)
    ax.set_xlim(0, 75)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Share of the 30 questions", color=MUTED, fontsize=9)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK)
    title(fig, "Exact-passage retrieval on 30 questions, by pipeline version",
          "5 passages per question. Source: eval/semantic_chunking_report.md")
    save(fig, "results_retrieval.png")


if __name__ == "__main__":
    plt.rcParams["font.family"] = "DejaVu Sans"
    corpus_size()
    chunk_lengths()
    answer_results()
    retrieval_results()
