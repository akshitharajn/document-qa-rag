import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .chunking import CHUNKERS, load_docs
from .ingest import MAX_FILE_BYTES, IngestError, extract_text, safe_name
from .llm import GroqClient
from .pipeline import RagService
from .retrieval import HashingEmbedder, build_embedder
from .sessions import MAX_DOCS, MAX_TOTAL_CHARS, SessionStore

ROOT = Path(__file__).resolve().parent.parent


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(4, ge=1, le=8)
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid"
    chunking: Literal["section", "fixed"] = "section"  # sample handbook only; uploads always use "section"
    session_id: str | None = Field(None, max_length=64)  # set to ask about the visitor's own documents


class TextUpload(BaseModel):
    text: str = Field(min_length=20, max_length=MAX_TOTAL_CHARS)
    name: str = Field("pasted-text", max_length=60)


def build_services(docs: dict[str, str], embedder, llm) -> dict[str, RagService]:
    return {name: RagService(docs, embedder, llm, name) for name in CHUNKERS}


def create_app(services: dict[str, RagService] | None = None, sessions: SessionStore | None = None) -> FastAPI:
    buckets: dict[str, deque] = defaultdict(deque)  # naive in-memory per-IP rate limiter

    def limit(request: Request, bucket: str, per_minute: int) -> None:
        # Behind a proxy (Render) the client IP is in X-Forwarded-For. This is a cost guard, not security.
        ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
        now, q = time.time(), buckets[f"{bucket}:{ip}"]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= per_minute:
            raise HTTPException(429, "Too many requests, please wait a minute.")
        q.append(now)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services is None:
            embedder, llm = build_embedder(config.EMBEDDER, config.EMBED_MODEL), GroqClient()
            app.state.services = build_services(load_docs(ROOT / "data" / "docs"), embedder, llm)
            app.state.sessions = SessionStore(embedder, llm, config.SESSION_TTL_MINUTES, config.MAX_SESSIONS)
        else:
            app.state.services = services
            app.state.sessions = sessions or SessionStore(HashingEmbedder(), None)
        yield

    app = FastAPI(title="Document Q&A (RAG with citations)", lifespan=lifespan)

    def new_session(request: Request, docs: dict[str, str]) -> dict:
        store: SessionStore = request.app.state.sessions
        try:
            session = store.create(docs)
        except IngestError as e:
            raise HTTPException(400, str(e))
        chunks = session.service.chunks
        return {
            "session_id": session.id,
            "documents": [
                {"name": name, "characters": len(text), "passages": sum(c.doc == name for c in chunks)}
                for name, text in docs.items()
            ],
            "passages": len(chunks),
            "expires_after_minutes": store.ttl_minutes,
        }

    @app.get("/api/health")
    def health(request: Request):
        svc = request.app.state.services["section"]
        return {"status": "ok", "chunks": len(svc.chunks), "llm_enabled": bool(svc.llm and svc.llm.available)}

    @app.get("/api/docs")
    def docs(request: Request):
        svc = request.app.state.services["section"]
        return {"documents": sorted({c.doc for c in svc.chunks})}

    @app.post("/api/upload")
    def upload(request: Request, files: list[UploadFile] = File(...)):
        limit(request, "upload", config.UPLOADS_PER_MIN)
        if len(files) > MAX_DOCS:
            raise HTTPException(400, f"At most {MAX_DOCS} files per upload.")
        docs: dict[str, str] = {}
        for f in files:
            data = f.file.read(MAX_FILE_BYTES + 1)  # never read more than the limit into memory
            try:
                text = extract_text(f.filename or "", data)
            except IngestError as e:
                raise HTTPException(413 if "larger than" in str(e) else 400, str(e))
            docs[safe_name(f.filename or "", docs)] = text
        return new_session(request, docs)

    @app.post("/api/upload-text")
    def upload_text(body: TextUpload, request: Request):
        limit(request, "upload", config.UPLOADS_PER_MIN)
        return new_session(request, {safe_name(body.name, {}): body.text.strip()})

    @app.delete("/api/session/{session_id}")
    def delete_session(session_id: str, request: Request):
        return {"deleted": request.app.state.sessions.delete(session_id)}

    @app.post("/api/ask")
    def ask(req: AskRequest, request: Request):
        limit(request, "ask", config.RATE_LIMIT_PER_MIN)
        if req.session_id:
            svc = request.app.state.sessions.get(req.session_id)
            if svc is None:
                raise HTTPException(410, "Your uploaded documents expired or were removed. Please upload them again.")
        else:
            svc = request.app.state.services[req.chunking]
        return svc.ask(req.question, req.top_k, req.mode)

    app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
    return app


app = create_app()
