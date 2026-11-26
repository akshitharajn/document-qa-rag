# Document Q&A: RAG with citations, abstention and an eval harness

Ask questions about a document set. Every answer cites the passage it came from, a deterministic
check flags answers the cited text doesn't support, and when the documents don't contain the answer
the app says "I don't know" instead of guessing.

> Demo data: a **fictional** company handbook (`data/docs/*.md`, 5 short documents). No real company.

**Live demo:** _add your Render URL here after deploying_

## Pipeline

```
question ──► hybrid retrieval over chunks (BM25 + embeddings, fused with RRF)
         ──► top-k numbered passages ──► Groq LLM: answer ONLY from them, cite chunk ids, or abstain (JSON)
         ──► citations validated (must be retrieved chunk ids)
         ──► faithfulness check (numbers + word support against the cited text only)
         ──► answer + citations + verdict   (no API key / LLM error → extractive fallback)
```

| Decision | Why |
|---|---|
| Two chunking strategies compared (`fixed` window vs `section` by heading) | Chunking changes what retrieval can find; the eval measures it instead of guessing. Section chunks carry a "Title > Heading" prefix. |
| Hybrid retrieval (BM25 + embeddings, RRF) | BM25 handles exact terms ("tier-1", "$500"), embeddings handle paraphrase ("work from Spain" ↔ "another country"). |
| Answer must cite valid retrieved ids | An answer with no valid citation is rejected and replaced by the extractive fallback. |
| Abstention is part of the contract | The LLM must set `answerable:false` when the passages lack the answer; the eval has unanswerable questions. |
| Faithfulness check is deterministic and generator-independent | Numbers in the answer must appear in the cited text and each sentence must be mostly supported. It is a lexical check: it catches invented numbers and off-topic claims, not subtle paraphrase errors. |
| BM25 / cosine in plain Python | Small corpus, readable, no numpy needed. |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                  # then put your Groq key in .env
export $(grep -v '^#' .env | xargs)                   # or set the variables however you prefer
uvicorn app.main:app --reload
# open http://localhost:8000
```

Offline (no model download, no key): `EMBEDDER=hashing uvicorn app.main:app`

## Evaluate

```bash
python -m eval.run_eval --embedder hashing                       # offline, extractive answers
python -m eval.run_eval --embedder fastembed --generator llm     # real embeddings + Groq (needs GROQ_API_KEY)
```

23 hand-labelled questions in `eval/questions.json`: 18 answerable (with the evidence phrase and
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
baseline. Report what you actually get, including if the LLM makes some metrics worse (for example
more answers failing the faithfulness check).

## Limitations (be upfront about these)

- 5 short documents and 23 questions: the metrics show the method works, they don't prove it generalises. On a corpus this small most retrievers score near 1.0, so retrieval differences are small.
- Labels were drafted from the documents by the repo author, not independent annotators. Review and extend them.
- The faithfulness check is lexical (numbers + word overlap), so it can miss wrong-but-similar-wording answers.
- No document upload on purpose: public uploads need abuse protection and storage.
- In-memory rate limiting per IP; it's a cost guard, not security.
- Free-tier hosting sleeps when idle, so the first request after a pause is slow.

## Deploy (Render, free tier)

1. Push this folder to a GitHub repo.
2. Render → New → Blueprint → select the repo (it reads `render.yaml`).
3. In the Render dashboard set `GROQ_API_KEY`. Never commit the key.
4. Open the service URL and paste it at the top of this README.

## Tests

```bash
pytest -q
```
