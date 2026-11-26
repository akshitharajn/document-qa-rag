"""Turn an uploaded file into plain text, with limits. Nothing is written to disk."""
import io
import re
from pathlib import Path

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}
MAX_FILE_BYTES = 2 * 1024 * 1024  # per file
MAX_PDF_PAGES = 60


class IngestError(ValueError):
    """A problem the user can fix (wrong type, too big, no text). The message is safe to show."""


def safe_name(filename: str, taken: dict | set) -> str:
    """A short, URL-safe document name that is unique within one upload."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(filename or "").stem).strip("-")[:40] or "document"
    name, n = stem, 2
    while name in taken:
        name, n = f"{stem}-{n}", n + 1
    return name


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise IngestError(f"'{filename}': only .txt, .md and .pdf files are supported.")
    if len(data) > MAX_FILE_BYTES:
        raise IngestError(f"'{filename}' is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")

    if ext == ".pdf":
        from pypdf import PdfReader  # imported lazily: only needed for PDFs

        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise IngestError(f"'{filename}' is password-protected.")
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages[:MAX_PDF_PAGES])
        except IngestError:
            raise
        except Exception as e:  # pypdf raises many different errors on damaged files
            raise IngestError(f"Could not read '{filename}' as a PDF.") from e
    else:
        text = data.decode("utf-8", errors="replace")

    text = text.replace("\x00", " ").strip()
    if len(text) < 20:
        raise IngestError(f"No readable text found in '{filename}' (scanned PDFs are not supported).")
    return text
