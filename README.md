# Document Q&A: RAG with citations, abstention and an eval harness

Ask questions about **your own documents** (upload `.txt`, `.md` or `.pdf` files, or paste text), or about
a built-in sample handbook. Every answer cites the passage it came from, a deterministic check flags answers
the cited text doesn't support, and when the documents don't contain the answer the app says "I don't know"
instead of guessing.

**Live demo:** _add your Render URL here after deploying_

## Two ways to use it

| | What it searches | How |
|---|---|---|
| **Your documents** | Files you upload (up to 5 files, 2 MB each) or pasted text | Indexed in memory for your session only |
| **Sample handbook** | A fictional company handbook (`data/docs/*.md`, 5 short documents) | The default, and what the eval measures |

Uploaded documents are **never written to disk**. They live in memory, are deleted after 30 minutes
without use (or when you click "Remove my documents"), and each visitor's documents are isolated from
everyone else's. Your text and questions are sent to a third-party LLM (Groq) to produce the answer, so
the UI warns against uploading anything confidential.

## Pipeline

```
files / text ──► extract text (pypdf for PDFs) ──► chunk ──► in-memory search index   (per session)

question ──► hybrid retrieval over chunks (BM25 + embeddings, fused with RRF)
         ──► top-k numbered passages ──► Groq LLM: answer ONLY from them, cite chunk ids, or abstain (JSON)
         ──► citations validated (must be retrieved chunk ids)
         ──► faithfulness check (numbers + word support against the cited text only)
         ──► answer + citations + verdict   (no API key / LLM error → extractive fallback)
```

| Decision | Why |
|---|---|
| Two chunking strategies compared (`fixed` window vs `section` by heading) | Chunking changes what retrieval can find; the eval measures it instead of guessing. Section chunks carry a "Title > Heading" prefix. Uploads use section chunking (it falls back to paragraph groups when there are no headings). |
| Hybrid retrieval (BM25 + embeddings, RRF) | BM25 handles exact terms ("tier-1", "$500"), embeddings handle paraphrase ("work from Spain" ↔ "another country"). |
| Answer must cite valid retrieved ids | An answer with no valid citation is rejected and replaced by the extractive fallback. |
| Abstention is part of the contract | The LLM must set `answerable:false` when the passages lack the answer; the eval has unanswerable questions. |
| Faithfulness check is deterministic and generator-independent | Numbers in the answer must appear in the cited text and each sentence must be mostly supported. It is a lexical check: it catches invented numbers and off-topic claims, not subtle paraphrase errors. |
| Upload limits + in-memory sessions | File type/size/page limits, at most 200 passages per upload, per-IP rate limits, random unguessable session ids, TTL and least-recently-used eviction (`app/ingest.py`, `app/sessions.py`). |
| BM25 / cosine in plain Python | Small corpus, readable, no numpy needed. |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
export GROQ_API_KEY=...                               # PowerShell: $env:GROQ_API_KEY="..."
uvicorn app.main:app --reload
# open http://localhost:8000
```

Offline (no model download): `EMBEDDER=hashing uvicorn app.main:app`

API: `POST /api/upload` (multipart `files`), `POST /api/upload-text`, `POST /api/ask` (add `session_id` to
ask about your documents), `DELETE /api/session/{id}`, `GET /api/health`.

## Evaluate

```bash
python -m eval.run_eval --embedder hashing                       # offline, extractive answers
python -m eval.run_eval --embedder fastembed --generator llm     # real embeddings + Groq (needs GROQ_API_KEY)
```

The eval runs on the **sample handbook** (uploads are different every time, so there's nothing fixed to
label). 23 hand-labelled questions in `eval/questions.json`: 18 answerable (with the evidence phrase and
accepted answer strings) and 5 unanswerable. A test checks that every evidence phrase exists in the documents.

Results with the **offline** setup (hashing embedder, extractive answers, no LLM). This is a weak baseline:

| Chunking | bm25 | dense | hybrid |
|---|---|---|---|
| fixed (22 chunks) | 0.94 / 0.81 | 0.94 / 0.79 | 0.94 / 0.80 |
| section (27 chunks) | 1.00 / 0.97 | 1.00 / 0.89 | 1.00 / 0.94 |

_(Hit@4 / MRR on answerable questions.)_

| Answering (section, hybrid, extractive) | Score |
|---|---|
| Answer accuracy (answerable) | 0.83 |
| False abstentions (answerable) | 0.11 |
| Correct abstention (unanswerable) | 1.00 |
| Citation points to evidence | 1.00 |
| Answers passing faithfulness check | 1.00 |

What the baseline's 3 failures show: it can't link "Spain" to "another country" or "online" to "core hours",
and picked the wrong sentence for "Who approves expenses above $500?". These are exactly the cases an LLM
generator and real embeddings should help with.

**TODO (you):** run the second command above with your Groq key and paste that table here, next to the
baseline. Report what you actually get, including if the LLM makes some metrics worse.

## Limitations (be upfront about these)

- Eval: 5 short documents and 23 questions; on a corpus this small most retrievers score near 1.0. Labels were drafted by the repo author, not independent annotators. The eval does not cover uploaded documents.
- The faithfulness check is lexical (numbers + word overlap), so it can miss wrong-but-similar-wording answers.
- PDFs: text-based PDFs only (no OCR for scans); tables and multi-column layouts may extract in a jumbled order.
- Uploads are capped (5 files, 2 MB each, 150k characters, 200 passages) so one visitor can't exhaust the free host. Indexing a large upload with real embeddings on a small CPU may take a while (untested on Render's free tier).
- Sessions live in the server's memory: a restart (or the free tier waking from sleep) deletes them, and the page then asks you to upload again.
- In-memory rate limiting per IP; it's a cost guard, not security.

## Deploy (Render, free tier)

1. Push this folder to a GitHub repo.
2. Render → New → Blueprint → select the repo (it reads `render.yaml`).
3. In the Render dashboard set `GROQ_API_KEY`. Never commit the key.
4. Open the service URL and paste it at the top of this README.

## Tests

```bash
pytest -q
```
