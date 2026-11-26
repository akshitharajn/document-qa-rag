import json
from pathlib import Path

import pytest

from app.answer import ABSTAIN, extractive_answer, verify
from app.chunking import build_chunks, fixed_chunks, load_docs, section_chunks
from app.main import build_services, create_app
from app.text import normalize as norm
from app.retrieval import BM25, HashingEmbedder, reciprocal_rank_fusion
from app.text import content_tokens, tokenize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def docs():
    return load_docs(ROOT / "data" / "docs")


@pytest.fixture(scope="module")
def services(docs):
    return build_services(docs, HashingEmbedder(), None)


def test_every_eval_evidence_phrase_exists_in_the_documents(docs):
    """Guards the labels: a typo in an evidence phrase would silently skew every retrieval metric."""
    corpus = norm(" ".join(docs.values()))
    for q in json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8")):
        if q["answerable"]:
            assert norm(q["evidence"]) in corpus, q["id"]


def test_section_chunks_keep_heading_with_text(docs):
    chunks = section_chunks("leave-policy", docs["leave-policy"])
    carry = next(c for c in chunks if c.heading == "Carry-over")
    assert "Leave Policy > Carry-over" in carry.text and "5 unused days" in carry.text


def test_fixed_chunks_overlap_and_cover_everything():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = fixed_chunks("d", text, size=40, overlap=10)
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]
    assert "w99" in chunks[-1].text


def test_chunk_ids_are_unique(docs):
    for strategy in ("fixed", "section"):
        ids = [c.id for c in build_chunks(docs, strategy)]
        assert len(ids) == len(set(ids))


def test_tokenizers():
    assert tokenize("Tier-1 cities, $180!") == ["tier-1", "cities", "180"]
    assert "carry" in content_tokens("carry-over days") and "day" in content_tokens("carry-over days")


def test_bm25_and_rrf():
    scores = BM25([tokenize(t) for t in ["python api", "kubernetes ops"]]).scores(tokenize("kubernetes"))
    assert scores[1] > 0 == scores[0]
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 3, 1]])
    assert max(fused, key=fused.get) == 2


def test_retrieval_finds_the_right_section(services):
    top = services["section"].retrieve("How many days of annual leave do I get?", 2, "bm25")
    assert top[0][0].doc == "leave-policy" and top[0][0].heading == "Annual leave"


def test_extractive_answer_and_abstention(services):
    svc = services["section"]
    good = svc.ask("How long is the probation period?")
    assert good["answerable"] and "90 days" in good["answer"] and good["citations"][0]["doc"] == "onboarding"
    assert good["verification"]["supported"] is True
    bad = svc.ask("What is the dress code?")
    assert bad["answerable"] is False and bad["answer"] == ABSTAIN and bad["citations"] == []


def test_verify_flags_invented_numbers_and_unsupported_claims(services):
    chunk = next(c for c in services["section"].chunks if c.heading == "Annual leave")
    assert verify("Employees receive 24 days of paid annual leave.", [chunk])["supported"]
    assert not verify("Employees receive 30 days of paid annual leave.", [chunk])["supported"]
    assert not verify("Employees may bring their dogs to the office.", [chunk])["supported"]
    assert not verify("Anything at all.", [])["supported"]


def test_extractive_threshold_abstains_on_unrelated_chunks(services):
    chunks = [c for c in services["section"].chunks if c.doc == "security"][:2]
    assert extractive_answer("How much does the CEO earn?", chunks)["answerable"] is False


def test_api(services):
    from fastapi.testclient import TestClient

    with TestClient(create_app(services)) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        assert "leave-policy" in client.get("/api/docs").json()["documents"]
        r = client.post("/api/ask", json={"question": "How many characters must my password have?", "chunking": "fixed"})
        assert r.status_code == 200 and r.json()["retrieved"]
        assert client.post("/api/ask", json={"question": "hi"}).status_code == 422
