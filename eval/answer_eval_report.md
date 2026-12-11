# Answer quality: baseline vs final pipeline

Ivan Ng ran both configurations through `eval/run_qa.py` on the 40-question ground-truth set from
our Challenge Advisor (`data/ground_truth_qa.json`, 4 questions per paper). Both runs use the
same model (`gemini-3.6-flash`), the same 5 passages per question (k = 5), and the same scoring code.

| | Baseline (Nov 21) | Final pipeline (Dec 9-10) |
| --- | --- | --- |
| Chunks | Recursive, 1,000 characters (918) | Semantic (1,106), `eval/semantic_chunking_report.md` |
| Ranking | Top 5 by similarity | Top 20 by similarity, reranked by `BAAI/bge-reranker-base`, best 5 kept |
| Prompt | First prompt | Niv's revised prompt (PR #30) |

## Results

| Measure (40 questions) | Baseline | Final pipeline | Change |
| --- | ---: | ---: | --- |
| Right paper among the 5 passages | 97% (39) | 97% (39) | same |
| Answer cites the right paper | 85% (34) | **95% (38)** | +10 points |
| Answer has at least one citation | 88% (35) | **97% (39)** | +10 points |
| Said "the sources don't contain this" (all 40 are answerable, so lower is better) | 15% (6) | **3% (1)** | -12 points |
| Key terms from the reference answer (average share) | 58% | **73%** | +15 points |

Answer-quality checks on the final pipeline (`eval/answer_checks.py`, word overlap, no Gemini calls):

| Check | Final pipeline |
| --- | ---: |
| Sentences backed by the passage they cite (average share) | 92% |
| Support for the cited passages (average) | 0.73 |
| Answers flagged for a possible unsupported claim or number | 5% (2) |
| Citations to a passage that was not retrieved | 0% |

## What we learned

- **Retrieval already found the right paper; the gains are in the answers.** The right paper was
  among the 5 passages for 39 of 40 questions in both runs. What improved is what the model did with
  them: 4 more answers cite the right paper and 4 more answers include a citation at all.
- **Far fewer unnecessary refusals.** The baseline said the sources didn't contain the answer for 6
  answerable questions; the final pipeline did it once. Better-ranked passages and a prompt that asks
  the model to answer what the sources support, then flag what is missing, both point this way.
- **More complete answers.** Answers now use 73% of the reference answer's key terms, up from 58%.
- **No invented citations**, and on average 92% of each answer's sentences are backed by the passage
  they cite. The 2 flagged answers are listed in the results file for a person to check.

## Caveats

- One run per configuration, 40 questions: each question is 2.5 points, and the model's answers vary
  a little from run to run.
- Three things changed at once (chunks, reranker, prompt), so this comparison can't split the gain
  between them. The retrieval comparison in the README measures chunking and reranking separately.
- The grounding checks compare words, not meaning: a correct paraphrase can be flagged and a wrong
  claim that reuses the passage's words can pass. A flag means "check this", not "wrong".
- Key-term coverage misses correct answers that use different words than the reference answer.
- The free tier allows 20 Gemini requests a day, so the final run took three sessions over two days.
  The script resumes where it stopped and retries failed questions, so every question has exactly
  one saved answer.

## Reproduce

```bash
python eval/run_qa.py --out eval/results/final_pipeline.jsonl   # 40 Gemini requests; resumes if stopped
python eval/run_qa.py --rescore --out eval/results/final_pipeline.jsonl   # re-run the checks, no Gemini
python app.py --fake   # then open "Test results" to compare the saved runs question by question
```

Results files are written to `eval/results/` (not committed: they hold full answers and passages).
