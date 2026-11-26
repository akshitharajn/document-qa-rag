import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .chunking import CHUNKERS, load_docs
from .llm import GroqClient
from .pipeline import RagService
from .retrieval import build_embedder

ROOT = Path(__file__).resolve().parent.parent


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(4, ge=1, le=8)
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid"
    chunking: Literal["section", "fixed"] = "section"


def build_services(docs: dict[str, str], embedder, llm) -> dict[str, RagService]:
    return {name: RagService(docs, embedder, llm, name) for name in CHUNKERS}


def create_app(services: dict[str, RagService] | None = None) -> FastAPI:
    hits: dict[str, deque] = defaultdict(deque)  # naive in-memory per-IP rate limiter

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services(
            load_docs(ROOT / "data" / "docs"),
            build_embedder(config.EMBEDDER, config.EMBED_MODEL),
            GroqClient(),
        )
        yield

    app = FastAPI(title="Document Q&A (RAG with citations)", lifespan=lifespan)

    @app.get("/api/health")
    def health(request: Request):
        svc = request.app.state.services["section"]
        return {"status": "ok", "chunks": len(svc.chunks), "llm_enabled": bool(svc.llm and svc.llm.available)}

    @app.get("/api/docs")
    def docs(request: Request):
        svc = request.app.state.services["section"]
        names = sorted({c.doc for c in svc.chunks})
        return {"documents": names}

    @app.post("/api/ask")
    def ask(req: AskRequest, request: Request):
        # Behind a proxy (Render) the client IP is in X-Forwarded-For. This is a cost guard, not security.
        ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
        now = time.time()
        q = hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= config.RATE_LIMIT_PER_MIN:
            raise HTTPException(429, "Too many requests, please wait a minute.")
        q.append(now)
        return request.app.state.services[req.chunking].ask(req.question, req.top_k, req.mode)

    app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
    return app


app = create_app()
