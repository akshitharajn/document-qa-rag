"""Two chunking strategies, compared in the eval.

fixed   - sliding window of N words with overlap. Simple, but cuts through sentences and sections.
section - split on markdown headings (keeping the heading with its text); long sections are split
          by paragraph. Each chunk is prefixed with "Doc title > Heading" so it is self-explanatory.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    heading: str
    text: str


def load_docs(folder: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md"))}


def fixed_chunks(doc: str, text: str, size: int = 40, overlap: int = 10) -> list[Chunk]:
    words = text.split()
    step = max(size - overlap, 1)
    out = []
    for n, start in enumerate(range(0, max(len(words), 1), step)):
        piece = words[start : start + size]
        if piece:
            out.append(Chunk(f"{doc}#{n}", doc, "", " ".join(piece)))
        if start + size >= len(words):
            break
    return out


def section_chunks(doc: str, text: str, max_words: int = 120) -> list[Chunk]:
    title, sections, heading, body = doc, [], "", []
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if body:
                sections.append((heading, body))
            heading, body = line[3:].strip(), []
        elif line.strip():
            body.append(line.strip())
    if body:
        sections.append((heading, body))

    out = []
    for heading, paragraphs in sections:
        group, count = [], 0
        for para in paragraphs:
            w = len(para.split())
            if group and count + w > max_words:
                out.append(_make(doc, title, heading, group, len(out)))
                group, count = [], 0
            group.append(para)
            count += w
        if group:
            out.append(_make(doc, title, heading, group, len(out)))
    return out


def _make(doc: str, title: str, heading: str, paragraphs: list[str], n: int) -> Chunk:
    label = f"{title} > {heading}" if heading else title
    return Chunk(f"{doc}#{n}", doc, heading, f"{label}\n" + " ".join(paragraphs))


CHUNKERS = {"fixed": fixed_chunks, "section": section_chunks}


def build_chunks(docs: dict[str, str], strategy: str) -> list[Chunk]:
    chunker = CHUNKERS[strategy]
    return [c for name, text in docs.items() for c in chunker(name, text)]
