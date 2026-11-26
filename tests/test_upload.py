"""Upload / session code, with the offline embedder and no network."""
import pytest
from fastapi.testclient import TestClient

from app.ingest import IngestError, extract_text, safe_name
from app.main import build_services, create_app
from app.retrieval import HashingEmbedder
from app.sessions import MAX_CHUNKS, MAX_DOCS, SessionStore

NOTES = "# Pet Policy\n\n## Cats\nEmployees may bring up to 2 cats to the office on Fridays.\n\n## Dogs\nDogs are not allowed in the lab.\n"


def make_pdf(text: str) -> bytes:
    """A tiny but valid one-page PDF containing `text`, with a real cross-reference table."""
    stream = f"BT /F1 18 Tf 20 100 Td ({text}) Tj ET"
    objects = [
        "<</Type/Catalog/Pages 2 0 R>>",
        "<</Type/Pages/Kids[3 0 R]/Count 1>>",
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 144]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        f"<</Length {len(stream)}>>\nstream\n{stream}\nendstream",
        "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<</Root 1 0 R/Size {len(objects) + 1}>>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    return out


# ---------------------------------------------------------------- ingest
def test_extract_text_from_txt_md_and_pdf():
    assert "2 cats" in extract_text("notes.md", NOTES.encode())
    assert extract_text("a.txt", "Plain text that is long enough.".encode()).startswith("Plain text")
    assert "Pets allowed: 2 cats" in extract_text("policy.pdf", make_pdf("Pets allowed: 2 cats"))


@pytest.mark.parametrize("name,data", [
    ("virus.exe", b"x" * 100), ("empty.txt", b"hi"), ("broken.pdf", b"this is not a pdf at all"),
    ("big.txt", b"a" * (2 * 1024 * 1024 + 1)),
])
def test_extract_text_rejects_bad_files_with_a_friendly_error(name, data):
    with pytest.raises(IngestError):
        extract_text(name, data)


def test_safe_name_sanitises_and_deduplicates():
    assert safe_name("../../etc/My Policy (final).PDF", set()) == "My-Policy-final"
    assert safe_name("a.txt", {"a"}) == "a-2"
    assert safe_name("", set()) == "document"


# ---------------------------------------------------------------- sessions
def _store(**kw):
    return SessionStore(HashingEmbedder(), None, **kw)


def test_session_answers_from_the_uploaded_document_only():
    store = _store()
    session = store.create({"pets": NOTES})
    svc = store.get(session.id)
    ans = svc.ask("How many cats may employees bring?")
    assert ans["answerable"] and "2 cats" in ans["answer"] and ans["citations"][0]["doc"] == "pets"
    assert svc.ask("How many days of annual leave do I get?")["answerable"] is False  # not in this document


def test_sessions_are_isolated():
    store = _store()
    a, b = store.create({"pets": NOTES}), store.create({"other": "Parking is free for all staff on weekends only."})
    assert store.get(a.id) is not store.get(b.id)
    assert {c.doc for c in store.get(b.id).chunks} == {"other"}


def test_session_expires_after_ttl_and_use_extends_it():
    now = [1000.0]
    store = _store(ttl_minutes=30, clock=lambda: now[0])
    s = store.create({"pets": NOTES})
    now[0] += 20 * 60
    assert store.get(s.id) is not None  # used at +20 min, which resets the timer
    now[0] += 20 * 60
    assert store.get(s.id) is not None  # still alive: only 20 minutes since last use
    now[0] += 31 * 60
    assert store.get(s.id) is None and len(store) == 0


def test_oldest_session_is_evicted_when_full():
    now = [0.0]
    store = _store(max_sessions=2, clock=lambda: now[0])
    first = store.create({"d1": NOTES})
    now[0] += 1
    second = store.create({"d2": NOTES})
    now[0] += 1
    third = store.create({"d3": NOTES})
    assert store.get(first.id) is None and store.get(second.id) and store.get(third.id)


def test_delete_session():
    store = _store()
    s = store.create({"pets": NOTES})
    assert store.delete(s.id) is True and store.get(s.id) is None and store.delete(s.id) is False


def test_limits_are_enforced():
    store = _store()
    with pytest.raises(IngestError):
        store.create({})
    with pytest.raises(IngestError):
        store.create({f"d{i}": NOTES for i in range(MAX_DOCS + 1)})
    with pytest.raises(IngestError):
        store.create({"huge": "word " * 40_000})  # over the total-characters limit
    with pytest.raises(IngestError):
        store.create({f"d{i}": "paragraph of some words here. " * 60 for i in range(5)} | {"x": "\n\n".join(["lots of words in a paragraph " * 5] * (MAX_CHUNKS * 2))})


# ---------------------------------------------------------------- API
@pytest.fixture()
def client():
    from app.chunking import load_docs
    from pathlib import Path

    docs = load_docs(Path(__file__).resolve().parent.parent / "data" / "docs")
    services = build_services(docs, HashingEmbedder(), None)
    with TestClient(create_app(services, SessionStore(HashingEmbedder(), None))) as c:
        yield c


def test_upload_ask_and_delete_flow(client):
    r = client.post("/api/upload", files=[("files", ("pets.md", NOTES.encode(), "text/markdown")),
                                          ("files", ("policy.pdf", make_pdf("Visitors must sign in at reception"), "application/pdf"))])
    assert r.status_code == 200, r.text
    body = r.json()
    assert {d["name"] for d in body["documents"]} == {"pets", "policy"} and body["expires_after_minutes"] == 30
    sid = body["session_id"]

    ans = client.post("/api/ask", json={"question": "How many cats may employees bring?", "session_id": sid}).json()
    assert ans["answerable"] and ans["citations"][0]["doc"] == "pets"
    pdf_ans = client.post("/api/ask", json={"question": "Where must visitors sign in?", "session_id": sid}).json()
    assert pdf_ans["answerable"] and "reception" in pdf_ans["answer"].lower()

    assert client.delete(f"/api/session/{sid}").json() == {"deleted": True}
    gone = client.post("/api/ask", json={"question": "How many cats?", "session_id": sid})
    assert gone.status_code == 410


def test_sample_handbook_still_works_without_a_session(client):
    r = client.post("/api/ask", json={"question": "How long is the probation period?"}).json()
    assert r["answerable"] and r["citations"][0]["doc"] == "onboarding"


def test_upload_text_and_bad_inputs(client):
    ok = client.post("/api/upload-text", json={"text": NOTES, "name": "My Notes"})
    assert ok.status_code == 200 and ok.json()["documents"][0]["name"] == "My-Notes"
    assert client.post("/api/upload", files=[("files", ("evil.exe", b"x" * 100, "application/octet-stream"))]).status_code == 400
    assert client.post("/api/upload", files=[("files", ("big.txt", b"a" * (2 * 1024 * 1024 + 5), "text/plain"))]).status_code == 413
    assert client.post("/api/upload-text", json={"text": "too short"}).status_code == 422
    assert client.post("/api/ask", json={"question": "anything?", "session_id": "does-not-exist"}).status_code == 410


def test_uploads_are_rate_limited(client):
    codes = [client.post("/api/upload-text", json={"text": NOTES}).status_code for _ in range(7)]
    assert codes[:5] == [200] * 5 and 429 in codes[5:]
