"""Answer generation, abstention and verification.

Two generators:
  llm        - Groq, told to answer ONLY from the numbered context and to cite chunk ids.
  extractive - no LLM: return the single best-matching sentence. Used when there is no API key or
               the LLM call fails, and as the baseline in the eval.

Verification is deterministic and independent of the generator: every cited id must be a retrieved
chunk, every number in the answer must appear in the cited text, and each sentence must be mostly
supported by the cited text. It flags unsupported answers instead of trusting the model.
"""
import re

from .chunking import Chunk
from .llm import GroqClient, LLMError
from .text import content_tokens

ABSTAIN = "I don't know based on the provided documents."

SYSTEM = f"""You answer questions about company documents.
Use ONLY the numbered context passages provided. Never use outside knowledge.
If the passages do not contain the answer, set "answerable" to false and "answer" to "{ABSTAIN}".
Otherwise answer in 1-2 short sentences and list the ids of the passages you used in "citations".
Return ONLY JSON: {{"answerable": true|false, "answer": "...", "citations": ["<id>", ...]}}"""


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [p for p in parts if p]


def extractive_answer(question: str, chunks: list[Chunk], threshold: float = 0.34) -> dict:
    """Best sentence by share of the question's content words it contains; abstain if too low."""
    q = set(content_tokens(question))
    best, best_score, best_chunk = "", 0.0, None
    for chunk in chunks:
        body = chunk.text.split("\n", 1)[-1]  # drop the "Title > Heading" prefix line
        for s in _sentences(body):
            score = len(q & set(content_tokens(s))) / max(len(q), 1)
            if score > best_score:
                best, best_score, best_chunk = s, score, chunk
    if best_chunk is None or best_score < threshold:
        return {"answerable": False, "answer": ABSTAIN, "citations": []}
    return {"answerable": True, "answer": best, "citations": [best_chunk.id]}


def llm_answer(client: GroqClient, question: str, chunks: list[Chunk]) -> dict:
    context = "\n\n".join(f"[{c.id}] {c.text}" for c in chunks)
    data = client.chat_json(SYSTEM, f"Context:\n{context}\n\nQuestion: {question}")
    citations = data.get("citations", [])
    if not isinstance(data.get("answer"), str) or not isinstance(citations, list):
        raise LLMError("unexpected JSON shape")
    return {
        "answerable": bool(data.get("answerable")),
        "answer": data["answer"],
        "citations": [c for c in citations if isinstance(c, str)],
    }


def verify(answer: str, cited: list[Chunk], min_support: float = 0.6) -> dict:
    """Deterministic faithfulness check against the cited chunks only."""
    source = " ".join(c.text for c in cited)
    source_tokens = set(content_tokens(source))
    source_numbers = set(re.findall(r"\d[\d,.:]*\d|\d", source))
    unsupported = []
    for s in _sentences(answer):
        toks = content_tokens(s)
        numbers = re.findall(r"\d[\d,.:]*\d|\d", s)
        support = sum(t in source_tokens for t in toks) / max(len(toks), 1)
        if support < min_support or any(n not in source_numbers for n in numbers):
            unsupported.append(s)
    return {"supported": bool(cited) and not unsupported, "unsupported_sentences": unsupported}
