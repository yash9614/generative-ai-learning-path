# Project 3 — Document Q&A / RAG

**Tier: Core.** Starter for [must-do project 3](../../MUST-DO-PROJECTS.md#3-document-qa--rag-pipeline-production-path).

The end-to-end deployable example: hybrid retrieval (BM25 and vectors, fused with reciprocal rank fusion), a lexical reranker, cited answers, a FastAPI `/ask` endpoint and an evaluation over 14 synthetic questions. It uses hashed bag-of-words vectors in every mode so the container needs no model download. The `groq` and `openai` providers change only the answer generation. For sentence-transformer embeddings and a cross-encoder, see the [hybrid RAG example](../../examples/hybrid-rag/README.md). [Starter 01](../../starter-templates/01_rag_chroma_citations.py) uses Chroma, and [starter 14](../../starter-templates/14_multimodal_qdrant_rag.py) covers multimodal Qdrant.

## Run

Run commands from the repository root. Windows PowerShell users can use the same `uv run` commands.

```bash
uv run --extra projects python projects/03-document-qa-rag/rag.py
uv run --extra projects pytest projects/03-document-qa-rag -p no:cacheprovider --disable-warnings
make run-project-3
```

`LLM_PROVIDER=offline` is the default and needs no API key. Use `--provider groq` or `--provider openai`, or set `LLM_PROVIDER`. The model id comes from `GROQ_MODEL` or `OPENAI_MODEL`.

```powershell
$env:LLM_PROVIDER = "groq"
uv run --extra projects python projects/03-document-qa-rag/rag.py
Remove-Item Env:LLM_PROVIDER
```

On Bash, prefix the command with `LLM_PROVIDER=groq`.

## Expected offline output

```text
Provider: offline
Query: How long does a refund take to reach my payment method?
Retrieved: refunds-1, refunds-2, cancel-1
Answer: Refunds are issued to the original payment method within 5 business days after the returned item is received. [refunds-1]
```

## Evaluate

```bash
uv run --extra projects python projects/03-document-qa-rag/eval.py
uv run --extra projects python projects/03-document-qa-rag/eval.py --url http://localhost:8003
```

The second command sends every question in [golden.jsonl](golden.jsonl) to a running service. MRR@3 counts only the three documents returned by the service. Groundedness is the share of answer words found in the retrieved text; it is a lexical proxy, not an LLM-judged faithfulness score.

## Run the API locally

```bash
uv run --extra projects uvicorn rag_api:create_app --factory --app-dir projects/03-document-qa-rag --port 8003
```

Open http://localhost:8003/docs to try `POST /ask` and `POST /upload`.

## Deploy with Docker Compose

```bash
docker compose -f projects/03-document-qa-rag/docker-compose.yml up --build -d
uv run --extra projects python projects/03-document-qa-rag/eval.py --url http://localhost:8003
docker compose -f projects/03-document-qa-rag/docker-compose.yml down
```

The default starts only the app, with an in-memory store, bound to localhost. The default compose file also defines Qdrant under the inactive `qdrant` profile.

## Optional Qdrant

Use the second, standalone compose file to run the app with Qdrant:

```bash
docker compose -f projects/03-document-qa-rag/docker-compose.qdrant.yml up --build -d
uv run --extra projects python projects/03-document-qa-rag/eval.py --url http://localhost:8003
docker compose -f projects/03-document-qa-rag/docker-compose.qdrant.yml down
```

Stop the first setup before starting the second because both publish port 8003. The app creates its own Qdrant collection at startup and deletes it on a clean shutdown. For a real model, set `LLM_PROVIDER` and the corresponding API key in the shell before starting Compose.

## What to measure

| Metric | What it tells you |
|--------|-------------------|
| Hit@3 | Whether a relevant chunk appears in the top 3 |
| MRR | How high the first relevant chunk is ranked |
| Groundedness / faithfulness | Whether the answer is supported by the retrieved chunks |
| Answer relevance | Whether the answer addresses the question |
| Latency | Time to retrieve and answer |
| Cost | Tokens or hosted calls per question |

## Results

Latency depends on the machine. Record your own values in the empty row; use the offline row to confirm that the pipeline works, and compare real models on the same inputs.

| Run | Questions | Hit@3 | MRR@3 | Groundedness | Avg latency (ms) |
| --- | --- | --- | --- | --- | --- |
| Offline baseline — vector only | 14 | 1.000 | 0.893 | 0.929 | 0.204 |
| Offline — hybrid (RRF) | 14 | 0.929 | 0.821 | 0.929 | 0.362 |
| Offline — hybrid + rerank | 14 | 0.929 | 0.821 | 0.929 | 0.427 |
| Your run |  |  |  |  |  |

Hybrid retrieval scores lower than vector-only retrieval on this small set. Use this as a starting point for improving retrieval; do not assume that adding a stage always helps.

## Definition of Done

- [ ] `POST /ask` returns a cited answer, uploads are validated and visible only to the uploading session, and the evaluation runs both in process and over HTTP.
- [ ] Runs offline with no API key, and the tests in this folder pass.
- [ ] Measured the items under "What to measure" and recorded at least one metric in the Results table.
- [ ] Evaluate a golden set of 10–20 items and record at least Hit@3 or groundedness/faithfulness.
- [ ] No shared global state: each run, session or app instance owns its mutable data.
- [ ] Screenshot saved: the API response with citations, a rejected upload, and the evaluation output from the running service.

## Safe by default

[rag_api.py](rag_api.py) rejects filenames containing path components, accepts only UTF-8 `.txt` and `.md` files with matching content types, and limits each upload to 100,000 bytes. Files are stored under unique server-generated names in a temporary directory that is removed on shutdown. Uploaded chunks belong to the uploading session; other sessions see only the built-in documents. Each app instance owns its knowledge base and upload directory.

```python
def save_upload(root: Path, filename: str, content_type: str, data: bytes) -> tuple[Path, str]:
    """Validate an upload and store it under a unique server-generated name."""
    if (not filename or "/" in filename or "\\" in filename or "\x00" in filename
            or filename in {".", ".."}):
        raise HTTPException(status_code=400, detail="Invalid filename")
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Only .txt and .md files are allowed")
    mime = (content_type or "").split(";")[0].strip().lower()
    if mime not in ALLOWED_TYPES[suffix]:
        raise HTTPException(status_code=415, detail="Content type does not match the file type")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 100000 bytes")
    if not data:
        raise HTTPException(status_code=400, detail="File is empty")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=415, detail="File must be UTF-8 text") from None
    if "\x00" in text or not text.strip():
        raise HTTPException(status_code=400, detail="File must contain readable text")

    base = root.resolve()
    target = (base / f"{uuid4().hex}{suffix}").resolve()
    if target.parent != base:
        raise HTTPException(status_code=400, detail="Invalid upload path")
    with target.open("xb") as handle:
        handle.write(data)
    return target, text
```

Session ids in this learning app are supplied by the client. Before exposing it publicly, add authentication and bind each session to the signed-in user. Use a reverse proxy or server limit to cap the size of incoming multipart requests as well.

## Optional extension: secure multi-role RAG

[secure-multi-role](secure-multi-role/README.md) is a 1-2 day exercise. It adds HTTP Basic authentication to a small `/ask` endpoint, looks up the caller's role on the server, filters chunks by department before retrieval, and ignores a forged `role` in the request body. Its pytest checks run offline.

## Files

[.dockerignore](.dockerignore), [Dockerfile](Dockerfile), [docker-compose.qdrant.yml](docker-compose.qdrant.yml), [docker-compose.yml](docker-compose.yml), [eval.py](eval.py), [golden.jsonl](golden.jsonl), [rag.py](rag.py), [rag_api.py](rag_api.py), [requirements.txt](requirements.txt), [test_project3.py](test_project3.py)
