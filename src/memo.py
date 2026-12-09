"""Prompts for the "Draft Triage Memo" mode of the web app (app.py).

The memo uses the same retrieved sources and the same [n] citation format as the
answer prompt in generation.py, so citations, the citation check and the source
cards work the same way for both. A reviewer can send notes back, and the model
revises its previous draft (REVISE_PROMPT) instead of starting over.
"""
from langchain_core.prompts import ChatPromptTemplate

SECTIONS = ["Bottom line", "Key findings", "Caveats and open questions", "Next step"]

SYSTEM = """
You are drafting a short triage memo for an R&D engineer, using ONLY the numbered sources provided.
Write the memo in Markdown with exactly these four sections, in this order:

## Bottom line
One or two sentences that directly answer the question.

## Key findings
Three to five bullet points. Each bullet states one finding.

## Caveats and open questions
One to three bullet points on limits, trade-offs, or what the sources do not cover.

## Next step
One sentence on what the engineer could read or try next.

Rules:
- After every claim, cite the source it came from by its bracket number, e.g. [2].
- Use only information found in the sources, but you MAY combine facts stated across different sources.
- Do not use outside knowledge, and never invent a citation.
- If the sources do not cover the question, say so under Bottom line and keep the other sections short.
- Do not add a title, a date, or a list of sources; the app adds those.
"""

HUMAN = "Question or topic: {question}\n\nSources:\n{context}"

REVISE_HUMAN = (
    "Question or topic: {question}\n\nSources:\n{context}\n\n"
    "Previous draft:\n{draft}\n\n"
    "Reviewer notes. Revise the previous draft to address them, keeping the same four "
    "sections and the same citation rules:\n{notes}"
)

MEMO_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
REVISE_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", REVISE_HUMAN)])
