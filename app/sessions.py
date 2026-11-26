"""Per-visitor document sets: uploaded text is indexed in memory, expires, and can be deleted.

Nothing is written to disk. A session is just a RagService over the visitor's documents, found by an
unguessable random id. It is dropped after SESSION_TTL_MINUTES without use, when the server holds too
many sessions (oldest first), or when the visitor deletes it.
"""
import secrets
import threading
import time
from dataclasses import dataclass, field

from .chunking import build_chunks
from .ingest import IngestError
from .llm import GroqClient
from .pipeline import RagService
from .retrieval import Embedder

MAX_DOCS = 5
MAX_TOTAL_CHARS = 150_000
MAX_CHUNKS = 200  # bounds the embedding work done per upload


@dataclass
class Session:
    id: str
    service: RagService
    created: float
    last_used: float = field(default=0.0)


class SessionStore:
    def __init__(self, embedder: Embedder, llm: GroqClient | None, ttl_minutes: float = 30,
                 max_sessions: int = 30, clock=time.time):
        self.embedder, self.llm = embedder, llm
        self.ttl = ttl_minutes * 60
        self.max_sessions = max_sessions
        self.clock = clock
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    @property
    def ttl_minutes(self) -> int:
        return int(self.ttl // 60)

    def _drop_expired(self, now: float) -> None:
        for sid in [s for s, v in self._sessions.items() if now - v.last_used > self.ttl]:
            del self._sessions[sid]

    def create(self, docs: dict[str, str]) -> Session:
        if not docs:
            raise IngestError("Add at least one document.")
        if len(docs) > MAX_DOCS:
            raise IngestError(f"At most {MAX_DOCS} documents per upload.")
        if sum(len(t) for t in docs.values()) > MAX_TOTAL_CHARS:
            raise IngestError(f"Too much text (limit {MAX_TOTAL_CHARS:,} characters in total).")
        if len(build_chunks(docs, "section")) > MAX_CHUNKS:
            raise IngestError("These documents are too long to index here; try shorter ones.")

        service = RagService(docs, self.embedder, self.llm, "section")  # the slow part, done outside the lock
        now = self.clock()
        session = Session(secrets.token_urlsafe(16), service, now, now)
        with self._lock:
            self._drop_expired(now)
            while len(self._sessions) >= self.max_sessions:  # evict the least recently used
                oldest = min(self._sessions.values(), key=lambda s: s.last_used)
                del self._sessions[oldest.id]
            self._sessions[session.id] = session
        return session

    def get(self, sid: str) -> RagService | None:
        now = self.clock()
        with self._lock:
            self._drop_expired(now)
            session = self._sessions.get(sid)
            if session:
                session.last_used = now
            return session.service if session else None

    def delete(self, sid: str) -> bool:
        with self._lock:
            return self._sessions.pop(sid, None) is not None

    def __len__(self) -> int:
        return len(self._sessions)
