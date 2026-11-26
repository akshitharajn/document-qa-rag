"""Evaluate retrieval and answering on a hand-labelled question set.

Usage (from the project root):
    python -m eval.run_eval --embedder hashing                    # offline, extractive answers
    python -m eval.run_eval --embedder fastembed --generator llm  # real embeddings + Groq (needs GROQ_API_KEY)

Part 1 - Retrieval: for answerable questions, is the gold evidence phrase inside a top-k chunk?
         Measured per chunking strategy and retrieval mode (Hit@k and MRR). Chunker-agnostic.
Part 2 - Answering (section chunking, hybrid): answer accuracy, abstention on unanswerable questions,
         false abstentions, citation correctness and faithfulness (deterministic check in app/answer.py).

Labels in eval/questions.json were drafted by the repo author from the documents. Review and extend them.
"""
import argparse
import json
from pathlib import Path

from app import config
from app.chunking import CHUNKERS, load_docs
from app.llm import GroqClient
from app.text import normalize as norm
from app.pipeline import RagService
from app.retrieval import build_embedder

HERE = Path(__file__).parent
ROOT = HERE.parent
K = 4


def retrieval_scores(svc: RagService, questions: list[dict], mode: str) -> tuple[float, float]:
    hit = rr = 0.0
    items = [q for q in questions if q["answerable"]]
    for q in items:
        ev = norm(q["evidence"])
        for rank, (chunk, _) in enumerate(svc.retrieve(q["question"], K, mode), start=1):
            if ev in norm(chunk.text):
                hit += 1
                rr += 1 / rank
                break
    return hit / len(items), rr / len(items)


def answer_scores(svc: RagService, questions: list[dict], use_llm: bool) -> dict[str, float]:
    ok = answered = cite_ok = faithful = 0
    abstain_ok = false_abstain = 0
    ans_items = [q for q in questions if q["answerable"]]
    un_items = [q for q in questions if not q["answerable"]]
    for q in ans_items:
        r = svc.ask(q["question"], K, "hybrid", use_llm=use_llm)
        if not r["answerable"]:
            false_abstain += 1
            continue
        answered += 1
        text = norm(r["answer"])
        ok += any(norm(a) in text for a in q["any_of"])
        cite_ok += any(norm(q["evidence"]) in norm(c["text"]) for c in r["citations"])
        faithful += bool(r["verification"] and r["verification"]["supported"])
    for q in un_items:
        abstain_ok += not svc.ask(q["question"], K, "hybrid", use_llm=use_llm)["answerable"]
    return {
        "Answer accuracy (answerable)": ok / len(ans_items),
        "False abstentions (answerable)": false_abstain / len(ans_items),
        "Correct abstention (unanswerable)": abstain_ok / len(un_items),
        "Citation points to evidence": cite_ok / max(answered, 1),
        "Answers passing faithfulness check": faithful / max(answered, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=config.EMBEDDER, choices=["fastembed", "hashing"])
    ap.add_argument("--generator", default="extractive", choices=["extractive", "llm"])
    ap.add_argument("--out", default=None, help="write the markdown report to this file")
    args = ap.parse_args()

    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    docs = load_docs(ROOT / "data" / "docs")
    embedder = build_embedder(args.embedder, config.EMBED_MODEL)
    llm = GroqClient()
    if args.generator == "llm" and not llm.available:
        raise SystemExit("--generator llm needs GROQ_API_KEY to be set")

    n_ans = sum(q["answerable"] for q in questions)
    lines = [
        f"Embedder: `{args.embedder}` | generator: `{args.generator}` | questions: {n_ans} answerable + {len(questions) - n_ans} unanswerable",
        "",
        f"### Retrieval (Hit@{K} / MRR on answerable questions)",
        "",
        "| Chunking | bm25 | dense | hybrid |",
        "|---|---|---|---|",
    ]
    services = {name: RagService(docs, embedder, llm, name) for name in CHUNKERS}
    for name, svc in services.items():
        cells = []
        for mode in ("bm25", "dense", "hybrid"):
            h, m = retrieval_scores(svc, questions, mode)
            cells.append(f"{h:.2f} / {m:.2f}")
        lines.append(f"| {name} ({len(svc.chunks)} chunks) | " + " | ".join(cells) + " |")

    lines += ["", "### Answering (section chunking, hybrid retrieval)", "", "| Metric | Score |", "|---|---|"]
    for metric, value in answer_scores(services["section"], questions, args.generator == "llm").items():
        lines.append(f"| {metric} | {value:.2f} |")

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
