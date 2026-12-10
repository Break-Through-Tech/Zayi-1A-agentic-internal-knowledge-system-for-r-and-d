"""Prompts the web app (app.py) uses on top of Niv's answer prompt (generation.py).

    MEMO_PROMPT            "Memo" mode: a five-section triage memo a reviewer can approve
    MEMO_REVISE_PROMPT     the memo again, rewritten to address the reviewer's notes
    ANSWER_REVISE_PROMPT   an answer rewritten to fix the sentences the citation check flagged

All of them use the same numbered sources and [n] citations as generation.PROMPT, so the
citation check, the passages and the PDF links work the same way for every mode. A
revision sends the previous text back with the notes, so the model edits its draft instead
of starting over.
"""
from langchain_core.prompts import ChatPromptTemplate

from generation import SYSTEM as ANSWER_SYSTEM

SECTIONS = ["Bottom line", "How it works", "Evidence", "Limitations", "Next step"]
NOT_COVERED = "Not covered by the sources."

MEMO_SYSTEM = f"""
You are drafting a short triage memo for an R&D engineer, using ONLY the numbered sources provided.
Write the memo in Markdown with exactly these five sections, in this order:

## Bottom line
One or two sentences that directly answer the question or topic.

## How it works
Two to four bullet points on the method or mechanism.

## Evidence
Two to four bullet points with the results the sources report: numbers, datasets, comparisons.

## Limitations
One to three bullet points on trade-offs, risks, or what the sources leave open.

## Next step
One sentence on what the engineer could read or try next.

Rules:
- After every claim, cite the source it came from by its bracket number, e.g. [2] or [1][3].
- Use only information found in the sources, but you MAY combine facts stated across different sources.
- If the sources don't cover a section, write "{NOT_COVERED}" under it instead of guessing.
- Do not use outside knowledge, and never invent a citation.
- Do not add a title, a date, or a list of sources; the app adds those.
"""

MEMO_HUMAN = "Question or topic: {question}\n\nSources:\n{context}"

MEMO_REVISE_HUMAN = (
    "Question or topic: {question}\n\nSources:\n{context}\n\n"
    "Previous draft:\n{draft}\n\n"
    "Reviewer notes. Revise the previous draft to address them, keeping the same five "
    "sections and the same citation rules:\n{notes}"
)

ANSWER_REVISE_HUMAN = (
    "Question: {question}\n\nSources:\n{context}\n\n"
    "Previous answer:\n{draft}\n\n"
    "A reviewer checked the previous answer against the sources and left these notes. "
    "Rewrite the answer to address them: keep every claim the sources support, fix or remove "
    "the rest, and cite every claim:\n{notes}"
)

MEMO_PROMPT = ChatPromptTemplate.from_messages([("system", MEMO_SYSTEM), ("human", MEMO_HUMAN)])
MEMO_REVISE_PROMPT = ChatPromptTemplate.from_messages([("system", MEMO_SYSTEM), ("human", MEMO_REVISE_HUMAN)])
ANSWER_REVISE_PROMPT = ChatPromptTemplate.from_messages([("system", ANSWER_SYSTEM), ("human", ANSWER_REVISE_HUMAN)])
