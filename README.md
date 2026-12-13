# Agentic Internal Knowledge System for R&D
 
A retrieval-augmented generation (RAG) system that answers technical questions about machine learning research papers, with citations back to the paper and page each answer comes from. Built by team Zayi 1A for Break Through Tech AI Studio, Fall 2026, with host company Zayi.
 
---
 
### 👥 **Team Members**
 
| Name                | GitHub Handle | Contribution |
|---------------------|---------------|--------------|
| Godwin Idowu        | @Gidowu       | Data exploration notebook, data profiling and cleaning for the 10 papers, fixed page-number artifacts and the ReAct font-encoding cipher, Gemini API key/config handling and tenacity retry with backoff |
| Ivan Ng             | @cybercommits | Turned the cleaning and chunking notebooks into reusable modules, ReAct decoding fix, 30-question retrieval evaluation (hit@k, MRR), end-to-end pipeline tests, Q&A runner over the ground-truth set, project board and PR reviews |
| Nivedha Aravindmali | @NvyGreen     | Document chunking notebook, generation prompt with numbered source citations |
| Tanish Gupta        | @tanish2007   | Embedding notebook with bge-small-en-v1.5, ChromaDB vector store, LangChain retriever and the shared `answer()` RAG chain |
 
---
 
## 🎯 **Project Highlights**
 
- Built a baseline RAG pipeline over 10 foundational ML papers (218 pages, about 122,000 words): text cleaning, semantic chunking into 1,106 passages, local embeddings with `BAAI/bge-small-en-v1.5`, a ChromaDB vector store, and answer generation with the Gemini API through LangChain.
- Every answer cites its sources by paper ID and page range, and the prompt instructs the model to say when the sources don't contain the answer instead of guessing.
- On our 30-question retrieval evaluation, the current pipeline (semantic chunks + reranker) finds the right paper in the top 5 for **97%** of questions and the exact supporting passage for **63%**, ranking it first for **33%** (up from 10% with the original recursive chunks).
- Found and fixed a font-encoding issue that had scrambled part of the ReAct paper's appendix text, which raised exact-passage retrieval from 53% to 57%.
- Gemini calls are wrapped in exponential backoff (tenacity) that retries only temporary errors (rate limits and server errors), and the test suite runs with a mocked Gemini so it uses no API quota.
- On the 40 ground-truth questions, the final pipeline (semantic chunks, reranker, revised prompt) cites the right paper in **95%** of answers (up from 85%), wrongly says the sources don't cover the question only **3%** of the time (down from 15%), and **never cites a passage it didn't retrieve** (`eval/answer_eval_report.md`).
- The whole **Draft Triage Memo** workflow runs end to end in Google Colab (`notebooks/draft_triage_memo.ipynb`): search, reranking, a cited five-part memo, the citation checks and a human approval step.
- The **Zayi 1A Research Desk** web app (`app.py`) puts the pipeline in the browser: every citation opens the exact PDF page with the supporting sentence highlighted, every sentence is checked against its source, triage memos need a person's approval, and a Test results page compares pipeline versions question by question.

---
 
## 👩🏽‍💻 **Setup and Installation**
 
**Requirements:** Python 3.11 or newer, and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). Each team member uses their own key.

**Quickest way to try it: Google Colab.** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Break-Through-Tech/Zayi-1A-agentic-internal-knowledge-system-for-r-and-d/blob/main/notebooks/draft_triage_memo.ipynb)
`notebooks/draft_triage_memo.ipynb` runs the whole Draft Triage Memo workflow in the browser with nothing to install locally: it searches the papers, reranks the passages, drafts a cited five-part memo, runs the citation checks and asks a person to approve the memo. Add your key in Colab under **Secrets** (the key icon on the left) as `GOOGLE_API_KEY`, turn on **Notebook access**, then choose **Runtime → Run all**. The first run takes about 5 to 10 minutes (installing packages, downloading the models and building the index) and uses 2 Gemini requests.

To run everything locally instead:
 
1. **Clone the repository**
```bash
   git clone https://github.com/Break-Through-Tech/Zayi-1A-agentic-internal-knowledge-system-for-r-and-d.git
   cd Zayi-1A-agentic-internal-knowledge-system-for-r-and-d
```
 
2. **Create a virtual environment and install dependencies.** Installing the CPU-only PyTorch first keeps the download small, and the project doesn't need a GPU.
```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt pytest
```
   On WSL, if the project folder is on the Windows drive (`/mnt/c/...`), create the virtual environment in your Linux home folder instead (for example `~/venvs/zayi`). Installing onto the Windows drive is very slow.
 
3. **Add your API key.** Create a file named `.env` in the repo root containing one line:
```
   GOOGLE_API_KEY=your_key_here
```
   `.env` is listed in `.gitignore`, so it is never committed. In Google Colab, add `GOOGLE_API_KEY` under **Secrets** (the key icon on the left) instead.
 
4. **Data.** The papers' pre-extracted text, the cleaned text and the chunks are already in `data/`, so no download is needed. To regenerate them:
```bash
   python src/cleaning.py      # data/curated_papers_text.json -> data/cleaned_papers_text.json
   python src/semantic_chunking.py   # -> data/chunks.json (semantic chunks used by the pipeline)
   python src/chunking.py            # optional: recursive baseline -> data/chunks_recursive.json
```
 
5. **Build the vector store** (a few minutes on CPU; downloads the embedding model the first time):
```bash
   python src/vector_store.py build
```
 
6. **Ask a question**
```bash
   python src/rag_chain.py "What does LoRA stand for?" -k 5
```

   Or open the **Zayi 1A Research Desk** in your browser (`app.py`, then go to http://127.0.0.1:7860):
```bash
   python app.py               # answers from Gemini; each answer is saved, so asking again is instant and free
   python app.py --fake        # test mode: real search and reranking, placeholder answers, no Gemini quota
   python app.py --get-papers  # download the ten PDFs from arXiv now, so opening a page never waits (no quota)
   python app.py --warm        # answer the example questions once and save them before a demo (uses quota)
```
   - **Answer**, **Memo** (a five-part triage memo: bottom line, how it works, evidence, limitations, next step) or **Passages only** (search and rerank, no Gemini request). Answers stream in as Gemini writes them, with math rendered.
   - **Every citation leads to its source.** Hover a citation and a line connects it to the sentence it rests on, highlighted in the passage beside the answer. Click it and the paper opens inside the app at that page, with the sentence highlighted on the real PDF.
   - **Every sentence is checked** with `eval/answer_checks.py`: sentences that cite nothing, don't match their passage, or contain numbers found in no passage get a red underline and a note. **Fix the flagged sentences** sends them back to Gemini with the reasons (one request), and **Show changes** marks what the fix changed.
   - **Off-topic questions cost nothing.** If even the best reranked passage barely matches the question, the app says the papers don't cover it instead of asking Gemini. You can still ask anyway. (The cut-off is `ZAYI_MIN_MATCH`, default 0.02.)
   - **Memos need a person.** Edit the memo yourself (it is checked again), send it back with notes, see what changed between drafts, then approve it. The approved Markdown file records who approved it, when, the checks and the notes; it can also be printed or saved as a PDF.
   - The pipeline trace shows each step and its time, each passage shows how far the reranker moved it and how well it matches, and the bookshelf on the first page lets you search only some papers.
   - **Test results** shows every run saved in `eval/results/` side by side: a before-and-after chart of the main measures, then each question, with both answers, their citations and their checks.
   - If Gemini is overloaded or out of quota, the passages still appear with a clear message. The page counts the requests it made today against the free tier's 20. If streaming ever fails with your library version, start the app with `ZAYI_STREAM=0`.
   - The page needs no build step and no internet apart from Gemini and the first download of each PDF: KaTeX, PDF.js and the fonts are in `ui/vendor/`.
   - The dark theme (the default) is a night sky drawn in code, with the library shown as stars in a telescope view over the Webb telescope's Pillars of Creation (image: NASA, ESA, CSA, STScI; see `ui/img/README.md`). The moon button switches to the light theme.
   - Interface designed by Ivan Ng ([github.com/cybercommits](https://github.com/cybercommits)), on the research pipeline built by the whole Zayi 1A team.
 
7. **Run the tests and evaluations**
```bash
   python -m pytest -v                       # full test suite (Gemini is mocked, no key needed)
   python -m pytest -v -m "not slow"         # skip the tests that build a Chroma store
   python eval/evaluate_retrieval.py         # retrieval metrics on our 30 Q&A pairs
```

8. **Run the full pipeline on the ground-truth set** (uses your Gemini quota; results are saved one question at a time, so rerunning the same command skips questions already done)
```bash
   python eval/run_qa.py --fake              # dry run: real retrieval, fake answers, no Gemini calls
   python eval/run_qa.py --limit 3           # try 3 questions first
   python eval/run_qa.py                     # all 40 questions -> eval/results/qa_run.csv
```
 
---
 
## 🏗️ **Project Overview**
 
This project is part of the [Break Through Tech AI Program](https://www.breakthroughtech.org/), where fellows work in teams on an applied machine learning challenge from a host company. Our host company is **Zayi**, a research-led innovation hub that builds AI and software systems for knowledge management and automation.
 
**Objective and scope.** Engineers at Zayi spend significant time manually reading dense research PDFs to extract architectural patterns for their R&D pipeline. Our goal is an internal knowledge system that retrieves the relevant passages from a curated set of ArXiv papers and drafts cited answers and summary memos, running as a local prototype in Google Colab. The target workflow is a **"Draft Triage Memo"**: given a specific technical question, produce a short memo that answers it and is grounded entirely in the source papers, with a citation for every claim. The project runs in three milestones:
 
| Month     | Milestone                         | Focus |
|-----------|-----------------------------------|-------|
| September | Data Exploration & Preprocessing  | EDA, text cleaning, chunking, embeddings, ChromaDB |
| October   | Modeling & Orchestration          | Baseline RAG chain with LangChain and Gemini, API error handling and backoff |
| November  | Evaluation & Hyperparameter Tuning | Evaluate against the 40-question ground-truth set, tune chunking, prompt and k-value |
 
**Why it matters.** A system that finds the exact supporting passage and cites it lets engineers verify an answer in seconds instead of rereading a paper, and it reduces the risk of acting on a confident but unsupported answer.
 
---
 
## 📊 **Data Exploration**
 
**Dataset.** A curated set of 10 ArXiv machine learning papers provided by Zayi, as pre-extracted per-page text in JSON (`data/curated_papers_text.json`), with links to the original PDFs.
 
| ArXiv ID   | Paper | Topic | Pages |
|------------|-------|-------|------:|
| 2005.11401 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | RAG | 19 |
| 2312.10997 | Retrieval-Augmented Generation for Large Language Models: A Survey | RAG Survey | 21 |
| 2310.11511 | Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection | Self-Correction | 30 |
| 2401.15884 | Corrective Retrieval Augmented Generation (CRAG) | Corrective RAG | 16 |
| 2210.03629 | ReAct: Synergizing Reasoning and Acting in Language Models | Agent Reasoning | 33 |
| 2307.03172 | Lost in the Middle: How Language Models Use Long Contexts | Context Windows | 18 |
| 2309.15217 | RAGAS: Automated Evaluation of Retrieval Augmented Generation | Evaluation | 8 |
| 2106.09685 | LoRA: Low-Rank Adaptation of Large Language Models | Model Architecture | 26 |
| 2205.14135 | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness | Systems | 34 |
| 2004.04906 | Dense Passage Retrieval for Open-Domain Question Answering | Embeddings | 13 |
 
Per-paper page, word and character counts are in `data/paper_profile_summary.csv`, and the exploration is in `notebooks/data_exploration.ipynb`.
 
**Preprocessing** (`src/cleaning.py`):
- Removed ArXiv headers, running page headers, and page numbers, including numbers that leaked across page boundaries.
- Rejoined words hyphenated across line breaks and normalized Unicode to plain ASCII.
- Repaired a font-encoding cipher in the ReAct paper's appendix, where the PDF's custom font had turned text into shifted characters.

**Challenges and assumptions.**
- PDF-extracted text is noisy: two-column layouts, headers and footers mixed into body text, and font-encoding artifacts.
- Each paper's References section produces chunks dense with other papers' titles. We tested removing them (918 chunks down to 736) and found no change in retrieval scores, so we kept them for now.
- Page numbers are tracked through cleaning and chunking so every chunk can be cited by page.

### EDA visualizations

![Corpus size per paper](data/eda_corpus_size.png)
*The 10 papers span 218 pages and ~122k words. Length varies widely: RAGAS is the shortest (~5k words, 8 pages), while ReAct and FlashAttention are the longest (~17k words, 33–34 pages).*

![Semantic chunk length distribution](data/eda_chunk_lengths.png)
*Semantic chunking produced 1,106 chunks averaging ~717 characters. Most fall in the 500–1,500 char target band; the smaller tail below 500 is short trailing sections (titles, headers, end-of-paper text).*

---
 
## 🧠 **Model Development**
 
**Pipeline**
 
```
question
  -> ChromaRetriever: top-k chunks by cosine similarity          (src/rag_chain.py, src/vector_store.py)
  -> numbered sources + prompt (answer only from the sources)    (src/generation.py)
  -> Gemini, with exponential backoff on rate limits             (src/gemini_client.py, src/config.py)
  -> answer text + citations (paper ID, title, pages)            (rag_chain.answer)
```
 
- **Chunking:** semantic chunking (`src/semantic_chunking.py`, the SemanticChunker algorithm on our bge-small model): each paper is split into sentences, each sentence is embedded together with 3 neighbours on each side, and the paper is cut where the distance between neighbouring windows is above its 80th percentile, with chunks kept between 500 and 1,500 characters. Page numbers are mapped back to every chunk (1,106 chunks, about 720 characters on average). Settings were tuned over 33 combinations (`eval/semantic_chunking_report.md`); the original `RecursiveCharacterTextSplitter` (1,000 characters, 125 overlap, 918 chunks) is kept in `src/chunking.py` as the baseline.
- **Embeddings:** `BAAI/bge-small-en-v1.5` from sentence-transformers, run locally, with the model's recommended query prefix for questions.
- **Vector store:** ChromaDB, persisted locally, cosine distance.
- **Generation:** Gemini through `langchain-google-genai`, temperature 0. The prompt requires a bracketed citation after every claim and the reply "The provided sources do not contain this information." when the answer isn't in the sources. Citations to source numbers that weren't retrieved are discarded.
- **Error handling:** tenacity retries rate limits (429), server errors (500, 502, 503, 504), timeouts and dropped connections with randomized exponential backoff (up to 6 attempts), and fails immediately on errors that can't succeed on retry, such as a bad key. The API key is read from `.env` or Colab Secrets and never printed.
- **Reranking:** Chroma returns the 20 closest chunks, then a local cross-encoder (`BAAI/bge-reranker-base`, `src/reranker.py`) reads each one together with the question and keeps the best 5 (about 5 s per question on a laptop CPU; `rerank=False` skips it).
- **Shared interface:** `answer(question, k=5)` returns the answer, its citations, and every retrieved source, so the evaluation scripts and the Colab notebook (`notebooks/draft_triage_memo.ipynb`) all use the same code path.

**Evaluation setup**
- **Retrieval set:** 30 questions across the 10 papers, each with evidence phrases from the paper (`eval/qa_pairs.json`). A retrieved chunk counts as correct if it comes from the expected paper and contains one of the evidence phrases.
- **Ground-truth set:** 40 questions from our Challenge Advisor, 4 per paper, each with a reference answer, expected section and key keywords (`data/ground_truth_qa.json`).
- **Metrics:** hit@1, hit@3 and hit@5 for the exact passage, MRR, paper hit@5 (any chunk from the right paper), and for generated answers: whether the right paper is cited and keyword coverage against the reference answer.
- **Answer-quality checks (PR #24):** `eval/answer_checks.py` scores each generated answer for citation support (do the cited chunks contain the key terms), grounding (are the answer's sentences and numbers found in the retrieved sources, a word-overlap approximation that makes no Gemini calls), and abstention, using 10 extra questions whose answers are not in the papers (`eval/unanswerable_qa.json`). Saved runs can be re-scored without calling Gemini again (`python eval/run_qa.py --rescore`).

---
 
## 📈 **Results & Key Findings**
 
**Retrieval on our 30-question set** (k = 5, bge-small embeddings, ChromaDB):
 
| Configuration | Chunks | hit@1 | hit@3 | hit@5 | MRR | Paper hit@5 |
|---------------|-------:|------:|------:|------:|----:|------------:|
| Before ReAct text fix | 918 | 0.10 | 0.33 | 0.53 | 0.25 | 0.97 |
| Recursive chunks (1,000 / 125) | 918 | 0.10 | 0.33 | 0.57 | 0.26 | 0.97 |
| Bibliography chunks removed | 736 | 0.10 | 0.33 | 0.57 | 0.26 | 0.97 |
| Semantic chunks, no reranker | 1,106 | 0.20 | 0.43 | 0.60 | 0.34 | 1.00 |
| **Semantic chunks + reranker bge-reranker-base (current pipeline)** | **1,106** | **0.33** | **0.53** | **0.63** | **0.44** | **0.97** |
| Recursive chunks + reranker ms-marco-MiniLM (for comparison) | 918 | 0.27 | 0.63 | 0.73 | 0.46 | - |
 
**Key findings**
- **Semantic chunking (November)** doubled how often the exact passage is ranked first (10% to 20%) and found the right paper for every question, at the cost of more, smaller chunks. With the same amount of text sent to Gemini it finds the passage about as often as recursive chunks, and the buffer size (how many neighbouring sentences are compared) mattered far more than the breakpoint threshold. Details: `eval/semantic_chunking_report.md`.
- **A cross-encoder reranker helps most on recursive chunks** (passage in top 5: 57% to 73%); on semantic chunks the gain is smaller (bge-reranker-base: ranked first 20% to 33%, about 5 s per question on CPU). It is on by default in `answer()` (retrieve 20, rerank, keep 5); pass `rerank=False` (or `--no-rerank` on the command line) for the faster path.
- **Retrieval finds the right paper almost every time (97%), but not always the right passage (57%).** The exact passage is ranked first only 10% of the time, so the most useful improvement for November is retrieving and ranking the precise passage, which is also the target our Challenge Advisor set.
- **Cleaning matters.** Fixing the scrambled ReAct appendix text alone raised exact-passage retrieval by 4 points.
- **Bibliography chunks were not hurting retrieval** on this set. None appeared in the top 5 for any question, with or without filtering.

**Answers on the 40-question ground-truth set** (`eval/run_qa.py`, gemini-3.6-flash, k = 5; full write-up in `eval/answer_eval_report.md`):

| Configuration | Right paper in top 5 | Cites right paper | Has a citation | Said "not covered" (lower is better) | Key terms |
|---------------|---------------------:|------------------:|---------------:|-------------------------------------:|----------:|
| Baseline: recursive chunks, no reranker, first prompt | 0.97 | 0.85 | 0.88 | 0.15 | 0.58 |
| **Final: semantic chunks + bge-reranker-base + revised prompt** | **0.97** | **0.95** | **0.97** | **0.03** | **0.73** |

- **The answers improved more than retrieval did.** The right paper was already among the 5 passages for 39 of 40 questions; the final pipeline cites it in 38 answers (up from 34) and refuses an answerable question once (down from 6).
- **Grounded answers:** in the final run, 92% of each answer's sentences are backed by the passage they cite on average, 2 answers are flagged for a person to check, and no answer cites a passage that wasn't retrieved.

---
 
## 🚀 **Next Steps**
 
**Current limitations**
- Exact-passage retrieval is 57% in the top 5, and the best passage is rarely ranked first.
- The evidence-phrase check is strict: a chunk that paraphrases the evidence counts as a miss, so these scores are a lower bound.
- ~~Answer quality is not yet measured at scale~~ Measured on the 40 ground-truth questions (`eval/answer_eval_report.md`). The grounding checks compare words, not meaning, so their thresholds would still benefit from tuning against human judgments.

**November plan**
- ~~Run the 40 ground-truth questions through the full pipeline with the answer-quality checks~~ Done (`eval/answer_eval_report.md`). The 10 unanswerable questions (`--with-unanswerable`) are still to run.
- ~~Switch from recursive to semantic chunking~~ Done: semantic chunking with tuned breakpoint threshold, buffer size and min/max chunk size (`eval/semantic_chunking_report.md`). A cross-encoder reranker (`BAAI/bge-reranker-base`) now reorders the top 20 chunks by default.
- Tune the prompt and the number of retrieved chunks (k) to improve citation accuracy.
- Run every configuration through the same evaluation and document the best one.

**With more time**
- Agentic self-correction with LangGraph: an evaluator step that rewrites the query and retrieves again when the context looks irrelevant.
- ~~A lightweight interface for the human-in-the-loop memo approval step~~ Done: `app.py` (see Setup step 6).
- A larger paper corpus and ground-truth Q&A set.

---

## 📁 **Repository Structure**

```
data/        Curated papers, cleaned text, chunks, and the ground-truth Q&A set
notebooks/   Data exploration, chunking and embedding notebooks, plus draft_triage_memo.ipynb (the full workflow in Colab)
src/         Pipeline: cleaning, chunking, vector store, retrieval, generation, config, Gemini client
eval/        Retrieval and full-pipeline evaluation scripts and Q&A sets
tests/       Pytest suite for the pipeline and components (Gemini is mocked)
app.py       Zayi 1A Research Desk web app (FastAPI backend that streams each pipeline step)
ui/          The web app page: index.html, styles.css, js/ (no build step), img/, vendor/ (KaTeX, PDF.js, fonts)
```
 
---
 
## 📝 **License**
 
License to be confirmed with our Challenge Advisor.
 
---
 
## 📄 **References**
 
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

Tools: [LangChain](https://python.langchain.com/), [ChromaDB](https://docs.trychroma.com/), [sentence-transformers](https://www.sbert.net/) with [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), [Gemini API](https://ai.google.dev/), [tenacity](https://tenacity.readthedocs.io/).
 
---
 
## 🙏 **Acknowledgements**
 
Thank you to our Challenge Advisor, **Jose Ambrosio**, for the project design, the curated dataset and the ground-truth Q&A set, and for his guidance throughout; to our AI Studio Coach; and to the Break Through Tech AI Studio team.
