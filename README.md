# Agentic Internal Knowledge System for R&D at Zayi

**Team Zayi 1A** · Break Through Tech AI Studio, Fall 2026 · Host company: **Zayi** · Challenge Advisor: **Jose Ambrosio**

Zayi's engineers spend significant time reading dense research PDFs to pull out architectural patterns for their R&D pipeline. We built a retrieval-augmented generation (RAG) system that answers technical questions about 10 foundational machine learning papers and drafts short **triage memos**, with a citation to the paper and page after every claim, so an engineer can go straight to the source instead of rereading the paper. It runs in Google Colab or on a laptop CPU, on the free tier of the Gemini API.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Break-Through-Tech/Zayi-1A-agentic-internal-knowledge-system-for-r-and-d/blob/main/notebooks/draft_triage_memo.ipynb) Run the whole Draft Triage Memo workflow in your browser, with nothing to install.

**[Watch the demo video](https://www.youtube.com/watch?v=EHtE6LWp65w)** · **[Final presentation slides (PDF)](docs/Zayi_1A_final_presentation.pdf)**

[![Zayi 1A Research Desk demo video](https://img.youtube.com/vi/EHtE6LWp65w/hqdefault.jpg)](https://www.youtube.com/watch?v=EHtE6LWp65w)

## Contents

- [Team](#team)
- [Highlights](#highlights)
- [Setup and Installation](#setup-and-installation)
- [Project Overview](#project-overview)
- [Data Exploration](#data-exploration)
- [Model Development](#model-development)
- [Code Highlights](#code-highlights)
- [Using the Research Desk](#using-the-research-desk)
- [Results and Key Findings](#results-and-key-findings)
- [Discussion and Reflection](#discussion-and-reflection)
- [Next Steps](#next-steps)
- [Repository Structure](#repository-structure)
- [License](#license)
- [References](#references)
- [Acknowledgements](#acknowledgements)

---

## Team

| Member | GitHub | Contributions |
|---|---|---|
| Godwin Idowu | [@Gidowu](https://github.com/Gidowu) | Data exploration and profiling (`notebooks/data_exploration.ipynb`, `data/paper_profile_summary.csv`); cleaning the 10 papers, including the page-number artifacts and the ReAct font-encoding cipher; Gemini key handling and retries with exponential backoff (`src/config.py`, `src/gemini_client.py`); the answer-quality checks and 10 unanswerable questions (`eval/answer_checks.py`, `eval/unanswerable_qa.json`), and re-scoring saved runs without new Gemini calls |
| Ivan Ng | [@cybercommits](https://github.com/cybercommits) | The cleaning and chunking modules (`src/cleaning.py`, `src/chunking.py`) and the ReAct decoding fix; the 30-question retrieval set and its evaluation (`eval/qa_pairs.json`, `eval/evaluate_retrieval.py`); end-to-end pipeline tests; the 40-question Q&A runner (`eval/run_qa.py`) and the baseline vs final answer evaluation (`eval/answer_eval_report.md`); designed and built the Research Desk web app (`app.py`, `ui/`) and the Colab notebook (`notebooks/draft_triage_memo.ipynb`); project board, PR reviews and most of the README |
| Nivedha "Niv" Aravindmali | [@NvyGreen](https://github.com/NvyGreen) | The document chunking notebook (`notebooks/chunking_documents.ipynb`) and the running-header cleanup; the generation prompt with numbered source citations, and the revised prompt the final pipeline uses (`src/generation.py`, PR #30); the EDA visualizations |
| Tanish Gupta | [@tanish2007](https://github.com/tanish2007) | Embeddings with `bge-small-en-v1.5` and the ChromaDB vector store (`notebooks/embedding_and_storage.ipynb`, `src/vector_store.py`); the LangChain retriever and the shared `answer()` chain (`src/rag_chain.py`); the semantic chunker and its parameter sweep (`src/semantic_chunking.py`, `eval/tune_semantic_chunking.py`); the cross-encoder reranker (`src/reranker.py`) |

**Challenge Advisor:** Jose Ambrosio (Zayi) designed the project and provided the curated papers and the 40-question ground-truth set.

---

## Highlights

- **Cited answers and memos over 218 pages of research.** Semantic chunking, local embeddings (`bge-small-en-v1.5`) in ChromaDB, a local cross-encoder reranker (`bge-reranker-base`) and Gemini (`gemini-3.6-flash`) answer questions about 10 papers with a paper-and-page citation after every claim.
- **Better answers than our first pipeline on the Challenge Advisor's 40 ground-truth questions:** the right paper is cited in 38 answers (was 34), the system wrongly says the papers don't cover an answerable question once (was 6 times), answers contain on average 73% of the reference answer's key terms (was 58%), and no answer cites a passage it didn't retrieve.
- **The exact supporting passage is ranked first more than 3× as often** on our 30-question retrieval set (33%, was 10%) after switching to semantic chunks and adding the reranker.
- **The Draft Triage Memo workflow runs end to end in Google Colab**, and the **Zayi 1A Research Desk** web app opens every citation on the real PDF page with the supporting sentence highlighted, flags sentences its sources don't back, and needs a person to approve each memo.
- **Built for a free budget:** embeddings, reranking and every answer check run locally with no LLM judge, evaluation runs resume within the Gemini free tier's 20 requests a day, and the 149 tests use a mocked Gemini.

---

## Setup and Installation

### Quick start in Google Colab

1. Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). Each person uses their own key.
2. Open [`notebooks/draft_triage_memo.ipynb` in Colab](https://colab.research.google.com/github/Break-Through-Tech/Zayi-1A-agentic-internal-knowledge-system-for-r-and-d/blob/main/notebooks/draft_triage_memo.ipynb).
3. Click the **key icon** (Secrets) on the left, add a secret named `GOOGLE_API_KEY` with your key as its value, and turn on **Notebook access**.
4. Choose **Runtime → Run all**. If Colab asks you to restart the session after installing, restart it and choose **Run all** again.

The first run takes about 5 to 10 minutes (installing packages, downloading the two models and building the index) and uses 2 Gemini requests. The notebook answers a question, drafts a cited five-part memo, runs the citation checks and asks a person to approve the memo.

### Run locally

**Requirements:** Python 3.11 or newer and a Gemini API key. No GPU is needed.

1. **Clone the repository.**
   ```bash
   git clone https://github.com/Break-Through-Tech/Zayi-1A-agentic-internal-knowledge-system-for-r-and-d.git
   cd Zayi-1A-agentic-internal-knowledge-system-for-r-and-d
   ```
2. **Create a virtual environment and install the dependencies.** Installing the CPU-only PyTorch first keeps the download small.
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt pytest
   ```
3. **Add your API key.** Create a file named `.env` in the repository root containing one line, `GOOGLE_API_KEY=your_key_here`. `.env` is listed in `.gitignore`, so it is never committed.
4. **Build the vector store.** The cleaned text and the 1,106 chunks are already in `data/`. This takes a few minutes on a CPU and downloads the embedding model the first time.
   ```bash
   python src/vector_store.py build
   ```
5. **Ask a question** from the command line, or start the web app and open http://127.0.0.1:7860.
   ```bash
   python src/rag_chain.py "How does LoRA reduce the number of trainable parameters?"
   python app.py
   ```
6. **Run the tests.** Gemini is mocked, so they need no key and use no quota.
   ```bash
   python -m pytest                  # all 149 tests
   python -m pytest -m "not slow"    # skip the tests that build a Chroma store
   ```

To rebuild the data files from the raw text, run `python src/cleaning.py` and then `python src/semantic_chunking.py` (`python src/chunking.py` makes the recursive baseline chunks). To reproduce every number in this README, see [Reproduce the results](#reproduce-the-results).

<details>
<summary><b>Troubleshooting</b></summary>

| Problem | Fix |
|---|---|
| `address already in use` when starting the web app | Another program is using port 7860. Run `python app.py --port 7861`. |
| `429` or "quota exceeded" from Gemini | The free tier allows 20 requests a day per model. Use `python app.py --fake` or **Passages only** (no Gemini requests), or wait for the daily reset at midnight Pacific time. |
| Installing is very slow on WSL | Create the virtual environment in your Linux home folder (for example `~/venvs/zayi`), not on the Windows drive (`/mnt/c/...`). |
| A Hugging Face warning about unauthenticated requests | Harmless: the models still download. |
| Colab prints pip dependency warnings | Harmless for this notebook. |
| Answers don't stream in the web app | Start it with `ZAYI_STREAM=0 python app.py`. |

</details>

---

## Project Overview

This project is part of the [Break Through Tech AI Program](https://www.breakthroughtech.org/), where fellows work in teams on an applied machine learning challenge from a host company. Our host, **Zayi**, is a research-led innovation hub that builds AI and software systems for knowledge management and automation.

**Objective.** Build an internal knowledge system that retrieves the relevant passages from a curated set of arXiv papers and drafts cited answers and **Draft Triage Memos**: given a technical question, a short structured memo that answers it, grounded entirely in the source papers, with a citation for every claim. The full brief is in [`Challenge-Project-Overview.md`](Challenge-Project-Overview.md).

**Scope.** The 10 curated machine learning papers, the Challenge Advisor's 40 ground-truth questions, and a local prototype (Google Colab or a laptop CPU, with the Gemini free tier) rather than a hosted service.

**Goals,** from the brief's success criteria:
- a working local prototype that runs the Draft Triage Memo workflow in a Colab notebook;
- retrieval accuracy checked against the ground-truth questions: does the system fetch the right paper and pages?
- structured, cited memos that need minimal correction by the reviewing engineer.

**Business relevance.** Reading dense papers to extract architectural patterns is slow, and acting on a confident but unsupported summary is risky. The system addresses both: it searches all 10 papers in seconds; every claim carries a citation to its paper and page, and the web app opens the cited page with the sentence highlighted, so checking a claim takes one click instead of a reread; sentences the sources don't back are flagged; questions the papers don't cover get "not covered" instead of a guess; and a memo is only final once a named person approves it. Everything runs on free tools, so trying it costs nothing.

**Milestones**

| Month | Milestone (from the brief) | What we delivered |
|---|---|---|
| September | Data exploration and preprocessing | Paper profiling, text cleaning (including the ReAct cipher repair), chunking, `bge-small` embeddings in ChromaDB, our 30-question retrieval set and its evaluation |
| October | Modeling and orchestration | The baseline LangChain + Gemini chain with numbered citations, tenacity backoff and key handling, the Q&A runner, the answer-quality checks |
| November | Evaluation and tuning | The baseline run on the 40 ground-truth questions, the revised prompt, the semantic chunking sweep and the reranker |
| December | Final pipeline and delivery | The final answer evaluation, the Research Desk web app, the Colab Draft Triage Memo notebook and the final presentation |

**Stretch goals**

| Stretch goal (from the brief) | Status |
|---|---|
| Local cross-encoder reranking | **Done.** `bge-reranker-base` reranks the top 20 passages by default; we also compared `ms-marco-MiniLM-L6-v2`. |
| Deterministic evaluation | **Done.** hit@k and MRR, key-term coverage, and citation and grounding checks, all without an LLM judge. ROUGE and BLEU were not added. |
| Human-in-the-loop interface | **Done.** The Research Desk (built with FastAPI instead of Gradio) and an approval step in the Colab notebook. |
| Agentic self-correction with LangGraph | Not started; first on our [next steps](#next-steps). |

---

## Data Exploration

### Datasets

| Dataset | Source | Size | Structure |
|---|---|---|---|
| `data/curated_papers_text.json` | Provided by Zayi: text pre-extracted from the arXiv PDFs | 10 papers, 218 pages, 121,577 words (0.9 MB) | One record per paper: `id`, `title`, `category`, `pdf_url`, `total_pages`, `pages` (`page_number`, `text`) |
| `data/ground_truth_qa.json` | Provided by Zayi (Challenge Advisor) | 40 questions, 4 per paper | `paper_id`, `paper_title`, `question`, `ground_truth_answer`, `expected_section`, `key_keywords` |
| `eval/qa_pairs.json` | Written by our team | 30 questions, 3 per paper | `id`, `paper_id`, `question`, `answer`, `evidence` (exact phrases from the paper) |
| `eval/unanswerable_qa.json` | Written by our team | 10 questions whose answers are not in the papers | `id`, `paper_id`, `answerable`, `category`, `question`, `probe_terms`, `key_keywords` |
| `data/cleaned_papers_text.json` | Made by `src/cleaning.py` | 10 papers (1.3 MB) | The same records plus `clean_full_text` |
| `data/chunks.json` | Made by `src/semantic_chunking.py` | 1,106 chunks (1.2 MB) | `page_content` and `metadata` (`paper_id`, `title`, `page_number`, `end_page`, `start_index`, ...) |
| The original PDFs | arXiv, linked in each record's `pdf_url` | About 18 MB for the 10 papers | Downloaded on demand by the web app, or all at once with `python app.py --get-papers` |

| arXiv ID | Paper | Topic | Pages | Words |
|---|---|---|---:|---:|
| 2005.11401 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | RAG | 19 | 9,885 |
| 2312.10997 | Retrieval-Augmented Generation for Large Language Models: A Survey | RAG survey | 21 | 15,860 |
| 2310.11511 | Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection | Self-correction | 30 | 16,143 |
| 2401.15884 | Corrective Retrieval Augmented Generation (CRAG) | Corrective RAG | 16 | 9,060 |
| 2210.03629 | ReAct: Synergizing Reasoning and Acting in Language Models | Agent reasoning | 33 | 16,970 |
| 2307.03172 | Lost in the Middle: How Language Models Use Long Contexts | Context windows | 18 | 9,773 |
| 2309.15217 | RAGAS: Automated Evaluation of Retrieval Augmented Generation | Evaluation | 8 | 4,919 |
| 2106.09685 | LoRA: Low-Rank Adaptation of Large Language Models | Model architecture | 26 | 13,347 |
| 2205.14135 | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness | Systems | 34 | 16,804 |
| 2004.04906 | Dense Passage Retrieval for Open-Domain Question Answering | Embeddings | 13 | 8,816 |
| | **Total** | | **218** | **121,577** |

### Preprocessing and cleaning

`src/cleaning.py` turns `curated_papers_text.json` into `cleaned_papers_text.json`:

- fixes ligatures and encoding artifacts (for example `ﬁ` becomes `fi`) and normalizes Unicode;
- removes the arXiv ID stamp, running page headers (such as "Published as a conference paper at ICLR 2023") and page numbers, including numbers that only stand out once pages are joined;
- rejoins words hyphenated across line breaks;
- decodes the ReAct paper's appendix, where a custom PDF font had turned the text into shifted characters (`repair_font_encoding_artifacts`).

Chunking then splits each paper by meaning (see [Model Development](#model-development)) and keeps the page range of every chunk, so every answer can cite its page.

**Assumptions**
- The pre-extracted text matches the PDFs. We did not re-parse the PDFs; the web app uses them only for display.
- References sections are kept. In our test, removing them (182 of the 918 recursive chunks) changed no retrieval score, and no bibliography chunk reached the top 5 for any question.
- A retrieved chunk counts as correct only if it comes from the right paper **and** contains one of the question's evidence phrases word for word (ignoring case and spacing). A chunk that paraphrases the evidence counts as a miss, so passage scores are a lower bound.
- All 40 ground-truth questions are answerable from the papers, so saying "not covered" to any of them is an error.

### EDA insights

![Bar chart of words per paper: ReAct is the longest at 16,970 words and 33 pages, RAGAS the shortest at 4,919 words and 8 pages.](docs/figures/eda_corpus_size.png)

*Paper length varies 3.5×, from RAGAS (4,919 words, 8 pages) to ReAct (16,970 words, 33 pages); the average paper has 12,158 words and 21.8 pages. Long papers supply most of the passages (155 chunks from the RAG survey, 45 from RAGAS), but our questions are spread evenly (3 retrieval and 4 ground-truth questions per paper), so every paper counts equally in the scores.*

![Histogram of the 1,106 semantic chunk lengths: mean 717 characters, 835 chunks (75%) between 500 and 1,500 characters, 271 shorter.](docs/figures/eda_chunk_lengths.png)

*The semantic chunks average 717 characters, and 75% fall in the 500–1,500 character target range. The 500-character minimum only applies when choosing where to cut, so the 271 shorter chunks are almost all pieces of longer chunks that were split to stay under 1,500 characters (only 4 are the last chunk of a paper). The 1,500 maximum keeps all but 9 chunks inside the embedding model's 512-token window.*

- **Overlapping topics.** Four papers are about RAG itself (RAG, the RAG survey, Self-RAG and CRAG), and DPR and Lost in the Middle are also about retrieval, so many questions have plausible matches in several papers. That is why we score the exact passage, not just the paper.
- **Noisy extraction.** Ligatures, running headers, page numbers, hyphenated line breaks and one scrambled appendix all had to be cleaned before chunking. Fixing the ReAct appendix alone added one question to exact-passage retrieval (hit@5 0.53 → 0.57).
- **Bibliographies are a large share of the text** (182 of 918 recursive chunks), but in our test none of those chunks reached the top 5 for any question.
- Notebooks: [`data_exploration.ipynb`](notebooks/data_exploration.ipynb) (profiling and cleaning), [`chunking_documents.ipynb`](notebooks/chunking_documents.ipynb) and [`embedding_and_storage.ipynb`](notebooks/embedding_and_storage.ipynb). The figures are regenerated with `python docs/make_figures.py`.

---

## Model Development

### Architecture

```mermaid
flowchart TB
    subgraph index ["Build the index (once)"]
        P["10 papers<br/>curated_papers_text.json"] --> CL["Clean the text<br/>src/cleaning.py"]
        CL --> SC["Split into 1,106 semantic chunks<br/>src/semantic_chunking.py"]
        SC --> DB[("ChromaDB<br/>bge-small-en-v1.5 embeddings")]
    end
    subgraph ask ["Answer a question"]
        Q["Question"] --> R["20 closest chunks<br/>by cosine similarity"]
        R --> RR["Rerank with bge-reranker-base<br/>and keep the best 5"]
        RR --> G{"Do the passages match<br/>the question?"}
        G -- "no" --> N["Say the papers don't cover it<br/>(no Gemini request)"]
        G -- "yes" --> LLM["Gemini writes the answer or memo<br/>with a citation after every claim"]
        LLM --> CK["Check citations and grounding<br/>eval/answer_checks.py"]
        CK --> H["A person reviews and approves"]
    end
    DB --> R
```

The coverage check and the approval step are part of the web app and the Colab notebook. The shared `answer()` function that the evaluation uses goes straight from reranking to Gemini.

1. **Chunking** (`src/semantic_chunking.py`). Each paper is split into sentences, and each sentence is embedded together with 3 neighbouring sentences on each side. The paper is cut where the distance between neighbouring windows is above its 80th percentile, but never before a chunk reaches 500 characters, and a chunk over 1,500 characters is split again at its biggest internal distance. The original `RecursiveCharacterTextSplitter` chunks (1,000 characters, 125 overlap, 918 chunks) are kept in `src/chunking.py` as the baseline.
2. **Embeddings and storage** (`src/vector_store.py`). `BAAI/bge-small-en-v1.5` from sentence-transformers runs locally, with the model's recommended query prefix for questions. Vectors are stored in a persistent local ChromaDB collection with cosine distance.
3. **Retrieval and reranking** (`src/rag_chain.py`, `src/reranker.py`). Chroma returns the 20 closest chunks. A cross-encoder (`BAAI/bge-reranker-base`) reads each one together with the question and keeps the best 5 (about 5 seconds per question on a laptop CPU).
4. **Generation** (`src/generation.py`). The 5 passages are numbered and labeled with paper and page. Gemini (`gemini-3.6-flash`, temperature 0, through `langchain-google-genai`) must answer only from them, cite a source number after every claim, and answer the part the sources support while noting what is missing. Citations to source numbers that weren't retrieved are dropped.
5. **Error handling** (`src/gemini_client.py`, `src/config.py`). tenacity retries rate limits (429), server errors (500, 502, 503, 504), timeouts and dropped connections with randomized exponential backoff (up to 6 attempts) and fails immediately on errors a retry can't fix, such as a bad key. The key is read from `.env` or Colab Secrets and never printed.

### Why these tools

| Choice | Why |
|---|---|
| **Semantic chunking**: 80th-percentile breakpoint, 3 neighbouring sentences, 500–1,500 characters | The brief asks for semantic chunking, and we tuned it in two stages: 24 combinations of breakpoint threshold and buffer size, then 9 combinations of minimum and maximum chunk size (`eval/semantic_chunking_report.md`). The buffer size mattered most (MRR 0.33 with 3 neighbours vs 0.14 with none). A 1,000-character maximum cut answers in half (hit@5 0.37), while 1,500 kept only 9 chunks over the embedding model's limit (22 at 2,000). Without a reranker, semantic chunks ranked the exact passage first twice as often as recursive chunks (20% vs 10%). |
| **`bge-small-en-v1.5`** embeddings | Free and local (no API quota), and small enough for a laptop CPU or Colab. |
| **ChromaDB** | Recommended in the brief; local and persistent, with metadata filters (the web app uses them to search only the papers you pick). |
| **`bge-reranker-base`** cross-encoder, top 20 → best 5 | A brief stretch goal: better ranking with no extra Gemini requests. On our semantic chunks it ranked the exact passage first for 33% of questions vs 20% for `ms-marco-MiniLM-L6-v2`, at about 5 s vs 0.7 s per question on CPU. |
| **`gemini-3.6-flash`** through `langchain-google-genai`, temperature 0 | The brief's model family, with a free tier. Temperature 0 keeps answers as repeatable as possible for evaluation. |
| **tenacity** backoff | Rate limits and overloads are common on the free tier; retrying only temporary errors keeps long evaluation runs alive. |
| **Word-overlap checks instead of an LLM judge** | A brief stretch goal: deterministic, free, and they don't spend the 20 requests a day. |
| **FastAPI and a plain HTML/JavaScript page** for the review interface (the brief suggests Gradio) | The review step needed pieces Gradio doesn't offer out of the box: a live trace of each pipeline step, an in-app PDF viewer with the cited sentence highlighted, and question-by-question comparisons of evaluation runs. The page needs no build step. |

### Evaluation setup

- **Retrieval** (`eval/qa_pairs.json`): 30 questions, 3 per paper, each with evidence phrases copied from the paper. Metrics: hit@1, hit@3 and hit@5 (the exact passage is in the top 1, 3 or 5), MRR (mean of 1 / rank of the first correct passage), paper hit@5 (any passage from the right paper in the top 5), and hit@budget (the exact passage appears within the first 5,000 characters retrieved, a fair comparison when chunk sizes differ).
- **Answers** (`data/ground_truth_qa.json`): the Challenge Advisor's 40 questions, 4 per paper, run through the whole pipeline with `eval/run_qa.py`. We count answers that cite the right paper, include a citation, and wrongly say the papers don't cover the question, and we measure the share of the reference answer's key terms in each answer.
- **Answer-quality checks** (`eval/answer_checks.py`, no Gemini calls): a sentence is **grounded** when at least half of its content words appear in the passage it cites, and an answer is **flagged** for a person when fewer than 75% of its sentences are grounded or it contains a number found in no passage. The checks also count citations to passages that weren't retrieved.
- **How this maps to the brief's metrics:** for top-k hit rate, the right paper is among the 5 passages for 39 of the 40 ground-truth questions, and the exact passage is in the top 5 for 63% of our 30 questions. For citation precision, no answer cites a passage that wasn't retrieved, and 92% of sentences are backed by the passage they cite. First-pass approval rate needs Zayi engineers to review memos, so it is not measured yet.

---

## Code Highlights

| File | Key functions | What it does |
|---|---|---|
| `src/cleaning.py` | `clean_papers`, `repair_font_encoding_artifacts`, `join_and_clean_pages` | Cleans the extracted text and decodes the ReAct cipher |
| `src/semantic_chunking.py` | `semantic_chunk_papers`, `group_sentences`, `SemanticSettings` | Cuts each paper where the topic changes, within 500–1,500 characters, and maps chunks back to pages |
| `src/vector_store.py` | `build_collection`, `query` | Embeds the chunks with `bge-small-en-v1.5` and stores them in ChromaDB |
| `src/reranker.py` | `CrossEncoderReranker` | Reorders the 20 candidates with `bge-reranker-base` |
| `src/rag_chain.py` | `answer`, `ChromaRetriever`, `build_chain`, `parse_citations` | The shared interface used by the evaluation, the notebook and the web app |
| `src/gemini_client.py` | `invoke_with_retry`, `is_retryable` | Gemini calls with exponential backoff on temporary errors only |
| `eval/answer_checks.py` | `check_grounding`, `check_citations`, `check_abstention` | Deterministic answer-quality checks |
| `eval/run_qa.py` | `run`, `rescore`, `keyword_coverage` | Runs the 40 questions, one saved answer at a time, so a stopped run resumes where it left off |
| `app.py` | `create_app`, `ask_events`, `coverage_of`, `check_answer` | The Research Desk: streams each pipeline step to the page, skips Gemini when no passage matches, and checks every sentence |

The whole pipeline is one call, and every caller uses the same code path:

```python
import sys
sys.path.insert(0, "src")
from rag_chain import answer

result = answer("How does LoRA reduce the number of trainable parameters?", k=5)
print(result["answer"])          # every claim ends with a citation such as [1]
for c in result["citations"]:    # the cited sources: paper ID, title and pages
    print(c["source"], c["paper_id"], c["title"], c["page_number"], c["end_page"])
```

`result["sources"]` holds all 5 retrieved passages with their rank and distance, and `answer(..., rerank=False)` skips the reranker.

---

## Using the Research Desk

The **Zayi 1A Research Desk** (`python app.py`, then open http://127.0.0.1:7860) puts the pipeline in the browser.

| Command | What it does | Gemini requests |
|---|---|---|
| `python app.py` | Starts the app. Each answer is saved, so asking the same question again is instant. | 1 per new answer |
| `python app.py --fake` | Test mode: real search and reranking, placeholder answers | 0 |
| `python app.py --get-papers` | Downloads the 10 PDFs from arXiv now, so opening a page never waits | 0 |
| `python app.py --warm` | Answers and saves the example questions before a demo | 1 per example |

- **Three modes:** **Answer**, **Memo** (five parts: bottom line, how it works, evidence, limitations, next step) and **Passages only** (search and rerank with no Gemini request). Answers stream in as Gemini writes them, with math rendered.
- **Every citation leads to its source.** Hover a citation to see the sentence it rests on in the passage; click it to open the paper inside the app at that page, with the sentence highlighted on the real PDF.
- **Every sentence is checked.** Sentences that don't match their passage, or contain numbers found in no passage, are underlined with the reason. **Fix the flagged sentences** sends them back to Gemini (one request), and **Show changes** marks what changed.
- **Off-topic questions cost nothing.** If even the best reranked passage barely matches the question (`ZAYI_MIN_MATCH`, default 0.02), the app says the papers don't cover it instead of calling Gemini.
- **Memos need a person.** Edit the memo, send it back with notes, compare drafts, then approve it. The approved Markdown file records who approved it, when, the checks and the notes.
- **Test results** compares the saved evaluation runs in `eval/results/` question by question, with both answers, their citations and their checks.
- The page counts today's Gemini requests against the free tier's 20 and needs no internet apart from Gemini and the first download of each PDF (KaTeX, PDF.js and the fonts are in `ui/vendor/`).
- The dark theme is a night sky drawn in code, with the papers shown as stars over the James Webb Space Telescope's Pillars of Creation (image: NASA, ESA, CSA, STScI). The moon button switches to the light theme.

Interface designed and built by Ivan Ng, on the research pipeline built by the whole Zayi 1A team.

---

## Results and Key Findings

### Answers: first pipeline vs final pipeline

![Dot plot comparing the first and final pipelines on 40 questions: right paper among the 5 passages 39 in both, answer cites the right paper 34 to 38, answer includes a citation 35 to 39, didn't wrongly say not covered 34 to 39.](docs/figures/results_answers.png)

Both runs use the same model (`gemini-3.6-flash`), the same 5 passages per question and the same scoring code ([`eval/answer_eval_report.md`](eval/answer_eval_report.md)).

| 40 ground-truth questions | First pipeline: recursive chunks, no reranker, first prompt | Final pipeline: semantic chunks, `bge-reranker-base`, revised prompt | Change |
|---|---:|---:|---:|
| Right paper among the 5 passages | 39 | 39 | 0 |
| Answer cites the right paper | 34 | **38** | +4 |
| Answer includes at least one citation | 35 | **39** | +4 |
| Wrongly said the papers don't cover it (lower is better) | 6 | **1** | −5 |
| Key terms from the reference answer (average share) | 58% | **73%** | +15 points |

| Checks on the final pipeline's answers | Result |
|---|---:|
| Sentences backed by the passage they cite (average share) | 92% |
| Reference key terms found in the cited passages (average share) | 73% |
| Answers flagged for a person to check | 2 of 40 |
| Citations to a passage that wasn't retrieved | 0 |

- **The answers improved more than retrieval did.** The right paper was among the 5 passages for 39 of 40 questions in both runs; what changed is what Gemini did with them.
- **Far fewer unnecessary refusals.** The first pipeline said the sources didn't contain the answer for 6 answerable questions; the final pipeline did it once.
- **More complete, well-grounded answers.** Answers contain on average 73% of the reference key terms (up from 58%), 92% of their sentences are backed by the passage they cite, and no answer invents a citation.

### Retrieval: chunking and reranking

![Grouped bar chart on 30 questions: exact passage ranked first 10%, 20% and 33%, and in the top 5 57%, 60% and 63%, for recursive chunks, semantic chunks, and semantic chunks with the reranker.](docs/figures/results_retrieval.png)

All on our 30 retrieval questions with 5 passages per question; one question is worth 0.03.

| Chunks, no reranker | Chunks | hit@1 | hit@3 | hit@5 | MRR | Paper hit@5 | hit@budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recursive, 1,000 characters (baseline) | 918 | 0.10 | 0.33 | 0.57 | 0.26 | 0.97 | 0.57 |
| Semantic (final settings) | 1,106 | 0.20 | 0.43 | 0.60 | 0.34 | 1.00 | 0.57 |

| 20 closest chunks, reranked, best 5 kept | hit@1 | hit@5 | MRR | hit@budget | Extra time per question (CPU) |
|---|---:|---:|---:|---:|---:|
| Recursive + `ms-marco-MiniLM-L6-v2` | 0.27 | 0.73 | 0.46 | 0.73 | ~0.6 s |
| Recursive + `bge-reranker-base` | 0.43 | 0.73 | 0.54 | 0.73 | ~6 s |
| Semantic + `ms-marco-MiniLM-L6-v2` | 0.20 | 0.60 | 0.36 | 0.60 | ~0.7 s |
| **Semantic + `bge-reranker-base` (final pipeline)** | **0.33** | **0.63** | **0.44** | **0.63** | ~5 s |

Through the Chroma store, the final pipeline scores hit@1 0.33, hit@3 0.53, hit@5 0.63, MRR 0.44 and paper hit@5 0.97 (`eval/evaluate_reranked_retrieval.py`).

- **Semantic chunking improved ranking, not coverage.** It doubled how often the exact passage is ranked first (10% → 20%) and found the right paper for every question, but with the same 5,000 characters of text it finds the evidence no more often than recursive chunks (hit@budget 0.57 for both).
- **The reranker helps on both kinds of chunks,** and `bge-reranker-base` was the stronger of the two we tried. In the final pipeline it raised the exact passage ranked first from 20% to 33%.
- **Cleaning mattered:** fixing the ReAct appendix raised hit@5 from 0.53 to 0.57.
- **The exact passage is the hard part.** The right paper is almost always in the top 5 (97%), but the exact passage is in the top 5 for 63% of questions and ranked first for 33%.

### Reproduce the results

| Result | Command | Gemini requests |
|---|---|---:|
| Semantic chunks without the reranker, plus the before-cleaning and no-bibliography comparisons | `python eval/evaluate_retrieval.py` | 0 |
| Chunking sweep and reranker comparison (`eval/semantic_chunking_report.md`) | `python eval/tune_semantic_chunking.py` | 0 |
| Final pipeline retrieval (semantic chunks + reranker) | `python eval/evaluate_reranked_retrieval.py` | 0 |
| Answers on the 40 ground-truth questions | `python eval/run_qa.py --out eval/results/final_pipeline.jsonl` | 40 |
| Re-run the answer checks on saved answers | `python eval/run_qa.py --rescore --out eval/results/final_pipeline.jsonl` | 0 |
| The figures in this README | `python docs/make_figures.py` | 0 |

The retrieval scripts need the Chroma store (`python src/vector_store.py build`). `run_qa.py` saves each answer as it goes (default output `eval/results/qa_run.jsonl` and `.csv`), so rerunning the same command skips questions already done; `--fake` runs real retrieval with placeholder answers and `--limit 3` tries 3 questions first. Results files stay in `eval/results/`, which is not committed because they hold full answers and passages.

---

## Discussion and Reflection

**What worked**
- **Measuring passages, not just papers.** Paper-level retrieval was 97% from the start, which looked finished; the exact passage was ranked first only 10% of the time. The stricter metric showed where to improve.
- **Semantic chunks plus a reranker** more than tripled how often the exact passage is ranked first (10% → 33%), and the sweep showed which setting mattered: comparing each sentence with its neighbours (buffer size), not the breakpoint threshold.
- **Cleaning before modeling.** The ReAct appendix fix was worth a full question on its own.
- **A better prompt and better passages cut refusals.** Asking the model to answer what the sources support and then note what is missing, together with better-ranked passages, took wrong "not covered" answers from 6 to 1. (The two changes went in together, so we can't split the credit.)
- **Designing for the free tier.** Deterministic checks, resumable runs, saved answers and a mocked Gemini in the tests let us evaluate 40 questions twice with 20 requests a day.

**What didn't work as well, and why**
- **Recursive chunks with the same reranker scored higher on our 30 questions** (exact passage first 43% vs 33%, in the top 5 73% vs 63%). That is a gap of 3 questions each. We kept semantic chunks because the brief and our Challenge Advisor asked for semantic chunking, but we never compared the two on answers, which is our first next step.
- **The reranker can push out the right paper.** For "Does adding more retrieved documents to the prompt always help?" (Lost in the Middle), the right paper was in the top 5 before reranking and dropped out after, which is why paper hit@5 fell from 1.00 to 0.97.
- **Semantic chunking alone didn't find more evidence.** With the same amount of text, both chunkers found it for 57% of questions; the gain was in ranking.
- **The checks compare words, not meaning.** A correct paraphrase can be flagged and a wrong claim that reuses the passage's words can pass, so a flag means "check this", not "wrong".
- **Small samples.** One run per configuration, 30 and 40 questions (one question is 2.5 to 3.3 points), and the model's answers vary a little between runs. Three things changed at once between the first and final pipelines.
- **Quota and overloads slowed us down.** The final answer run took three sessions over two days.

---

## Next Steps

1. **Compare recursive and semantic chunks on answers** (both with `bge-reranker-base`), and test each change on its own, so the gains can be split between chunking, reranking and the prompt.
2. **Agentic self-correction with LangGraph** (stretch goal): grade the retrieved passages, rewrite the query and search again when they are weak, and redraft when too few sentences are grounded (for example, below 90%).
3. **Run the 10 unanswerable questions** (`python eval/run_qa.py --with-unanswerable`) to measure how often the system correctly says "not covered".
4. **Add evidence quotes or page numbers to the 40 ground-truth questions,** so the brief's page-level hit rate can be measured on the advisor's own questions.
5. **Measure first-pass approval** with Zayi engineers reviewing memos, and use their judgments to tune the word-overlap checks or replace them with an embedding-based scorer.
6. **Repeat each run several times, and grow the corpus and the question sets** so that a single question moves the scores less.

---

## Repository Structure

```
├── app.py                          Zayi 1A Research Desk web app (FastAPI)
├── src/                            the pipeline
│   ├── cleaning.py                 text cleaning and the ReAct cipher repair
│   ├── semantic_chunking.py        semantic chunker (used by the pipeline)
│   ├── chunking.py                 recursive baseline chunks and page mapping
│   ├── vector_store.py             bge-small embeddings in ChromaDB
│   ├── reranker.py                 bge-reranker-base cross-encoder
│   ├── rag_chain.py                retriever, chain and the shared answer()
│   ├── generation.py               answer prompt and numbered sources
│   ├── app_prompts.py              memo and revision prompts for the web app
│   ├── gemini_client.py            Gemini client with retries and backoff
│   └── config.py                   model settings and API key loading
├── data/                           papers, cleaned text, chunks and the ground-truth questions
├── eval/                           evaluation scripts, question sets and reports
├── notebooks/                      EDA, chunking, embedding, and the Colab Draft Triage Memo
├── tests/                          149 pytest tests (Gemini is mocked)
├── ui/                             the web app page: HTML, CSS, JavaScript, images, vendored libraries
├── docs/                           final presentation slides, make_figures.py and the README figures
├── Challenge-Project-Overview.md   the project brief from Zayi
├── Getting-Started-for-Fellows.md  Break Through Tech's setup guide
├── requirements.txt
└── pytest.ini
```

---

## License

This project is not released under an open-source license. The code and documentation are shared to document Team Zayi 1A's work for Break Through Tech AI Studio and Zayi; please ask Zayi and the team before reusing them. The 10 papers belong to their authors (see [References](#references)), and the paper text in `data/` was provided by Zayi for this project. Third-party files keep their own licenses: KaTeX (MIT), PDF.js (Apache-2.0) and the fonts (SIL OFL 1.1) in `ui/vendor/`, and the Pillars of Creation image (NASA, ESA, CSA, STScI) in `ui/img/`, credited in [`ui/img/README.md`](ui/img/README.md). No endorsement by these organizations is implied.

---

## References

The 10 papers in the dataset:

1. Lewis et al., 2020. [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
2. Gao et al., 2023. [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997)
3. Asai et al., 2023. [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)
4. Yan et al., 2024. [Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884)
5. Yao et al., 2022. [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
6. Liu et al., 2023. [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)
7. Es et al., 2023. [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217)
8. Hu et al., 2021. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
9. Dao et al., 2022. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
10. Karpukhin et al., 2020. [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)

Tools: [LangChain](https://python.langchain.com/), [ChromaDB](https://docs.trychroma.com/), [sentence-transformers](https://www.sbert.net/) with [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base), the [Gemini API](https://ai.google.dev/), [tenacity](https://tenacity.readthedocs.io/), [FastAPI](https://fastapi.tiangolo.com/), [KaTeX](https://katex.org/) and [PDF.js](https://mozilla.github.io/pdf.js/).

---

## Acknowledgements

Thank you to our Challenge Advisor, **Jose Ambrosio**, for the project design, the curated dataset and the ground-truth questions, and for his guidance and feedback throughout; to our AI Studio Coach; and to the Break Through Tech AI Studio team. The Pillars of Creation image is courtesy of NASA, ESA, CSA and STScI.
