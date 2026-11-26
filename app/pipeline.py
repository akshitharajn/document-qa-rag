"""question -> hybrid retrieval over chunks -> grounded answer with citations -> verification."""
from . import answer as ans
from .chunking import Chunk, build_chunks
from .llm import GroqClient, LLMError
from .retrieval import Embedder, HybridIndex


class RagService:
    def __init__(self, docs: dict[str, str], embedder: Embedder, llm: GroqClient | None = None, chunking: str = "section"):
        self.chunking = chunking
        self.llm = llm
        self.chunks: list[Chunk] = build_chunks(docs, chunking)
        self.by_id = {c.id: c for c in self.chunks}
        self.index = HybridIndex([c.text for c in self.chunks], embedder)

    def retrieve(self, question: str, top_k: int = 4, mode: str = "hybrid"):
        return [(self.chunks[h.index], h) for h in self.index.search(question, mode)[:top_k]]

    def ask(self, question: str, top_k: int = 4, mode: str = "hybrid", use_llm: bool = True) -> dict:
        retrieved = self.retrieve(question, top_k, mode)
        chunks = [c for c, _ in retrieved]

        result, generator = None, "extractive"
        if use_llm and self.llm is not None and self.llm.available and chunks:
            try:
                result, generator = ans.llm_answer(self.llm, question, chunks), "llm"
            except LLMError:
                result = None
        if result is not None:
            valid = [c for c in result["citations"] if c in {x.id for x in chunks}]
            if result["answerable"] and not valid:
                result = None  # an answer with no valid citation is not acceptable; fall back
            else:
                result["citations"] = valid
        if result is None:
            result, generator = ans.extractive_answer(question, chunks), "extractive"

        cited = [self.by_id[c] for c in result["citations"]]
        verification = ans.verify(result["answer"], cited) if result["answerable"] else None
        return {
            "question": question,
            "answer": result["answer"],
            "answerable": result["answerable"],
            "generator": generator,
            "citations": [
                {"id": c.id, "doc": c.doc, "heading": c.heading, "text": c.text} for c in cited
            ],
            "verification": verification,
            "retrieved": [
                {"id": c.id, "doc": c.doc, "heading": c.heading, "score": round(h.score, 4),
                 "bm25_rank": h.bm25_rank, "dense_rank": h.dense_rank}
                for c, h in retrieved
            ],
        }
