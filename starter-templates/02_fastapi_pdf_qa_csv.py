"""
Starter 02 - Safe FastAPI service: PDF -> interview questions + answers -> CSV.

Adapted from generative-ai-mastery/Materials/Interview Question Creator (app.py, src/helper.py, src/prompt.py).
Fixes applied compared with the reference:
  * client filenames are never trusted (UUID names, PDF validation)
  * each job gets its own output CSV (no shared QA.csv overwritten by other users)
  * the long pipeline runs in the background; clients poll job status
  * questions are requested as a JSON list instead of splitting lines
  * empty PDF pages are skipped; page documents keep metadata

Usage:
    pip install fastapi uvicorn python-multipart langchain langchain-openai langchain-community \
        langchain-text-splitters faiss-cpu pypdf python-dotenv
    cp .env.example .env   # add OPENAI_API_KEY
    uvicorn 02_fastapi_pdf_qa_csv:app --reload --port 8000
    # POST /upload (multipart file)  -> {"pdf_id": ...}
    # POST /jobs/{pdf_id}            -> {"job_id": ...}
    # GET  /jobs/{job_id}            -> status, and download URL when finished
"""
from __future__ import annotations

import csv
import json
import threading
import uuid
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse

load_dotenv()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")  # override in .env

BASE = Path(__file__).resolve().parent
UPLOAD_DIR = BASE / "uploads"
OUTPUT_DIR = BASE / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_QUESTIONS = 15

app = FastAPI(title="PDF Interview Question Creator")
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()

QUESTION_PROMPT = """You are an expert at creating interview and practice questions from study material.
Read the text below and write up to {max_q} clear questions that test understanding of the important ideas.
Return ONLY a JSON array of strings, e.g. ["Question 1?", "Question 2?"].

------------
{text}
------------
"""


def _pdf_path(pdf_id: str) -> Path:
    if not pdf_id.isalnum():
        raise HTTPException(400, "Invalid pdf_id")
    path = UPLOAD_DIR / f"{pdf_id}.pdf"
    if not path.exists():
        raise HTTPException(404, "Unknown pdf_id")
    return path


@app.post("/upload")
async def upload(file: UploadFile):
    if file.content_type != "application/pdf":
        raise HTTPException(400, "Only PDF files are accepted")
    pdf_id = uuid.uuid4().hex
    dest = UPLOAD_DIR / f"{pdf_id}.pdf"
    size = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, "File too large")
            out.write(chunk)
    with dest.open("rb") as f:
        if f.read(5) != b"%PDF-":
            dest.unlink(missing_ok=True)
            raise HTTPException(400, "File is not a valid PDF")
    return {"pdf_id": pdf_id}


def _parse_questions(raw: str) -> list[str]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("[") :]
    try:
        data = json.loads(raw)
        return [str(q).strip() for q in data if str(q).strip()][:MAX_QUESTIONS]
    except json.JSONDecodeError:
        # Fallback: keep lines that look like questions
        return [l.strip() for l in raw.splitlines() if l.strip().endswith("?")][:MAX_QUESTIONS]


def run_pipeline(job_id: str, pdf_path: Path) -> None:
    try:
        from langchain_community.document_loaders import PyPDFLoader
        from langchain_community.vectorstores import FAISS
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        pages = [p for p in PyPDFLoader(str(pdf_path)).load() if p.page_content.strip()]
        if not pages:
            raise ValueError("No extractable text in PDF (scanned PDF? try OCR).")

        # Large chunks for question generation (fewer calls), small chunks for answering.
        big_chunks = RecursiveCharacterTextSplitter(chunk_size=12000, chunk_overlap=500).split_documents(pages)
        small_chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(pages)

        llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.3, reasoning_effort="none")
        q_prompt = ChatPromptTemplate.from_template(QUESTION_PROMPT)

        questions: list[str] = []
        for chunk in big_chunks:
            msg = (q_prompt | llm).invoke({"text": chunk.page_content, "max_q": MAX_QUESTIONS})
            questions.extend(_parse_questions(msg.content))
        # de-duplicate while preserving order
        questions = list(dict.fromkeys(questions))[:MAX_QUESTIONS]

        store = FAISS.from_documents(small_chunks, OpenAIEmbeddings(model="text-embedding-3-small"))
        retriever = store.as_retriever(search_kwargs={"k": 4})
        a_prompt = ChatPromptTemplate.from_messages([
            ("system", "Answer the question using only the context. If not present, say you don't know.\n\n{context}"),
            ("human", "{input}"),
        ])
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

        # LCEL retrieval chain (LangChain 1.x). Legacy alternative:
        #   from langchain_classic.chains import create_retrieval_chain
        #   from langchain_classic.chains.combine_documents import create_stuff_documents_chain
        def format_docs(docs):
            return "\n\n".join(d.page_content for d in docs)

        answer_chain = RunnableParallel(
            context=RunnableLambda(lambda x: x["input"]) | retriever,
            input=RunnableLambda(lambda x: x["input"]),
        ) | RunnablePassthrough.assign(
            answer=RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
            | a_prompt | llm | StrOutputParser()
        )

        out_path = OUTPUT_DIR / f"QA_{job_id}.csv"
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Question", "Answer"])
            for q in questions:
                answer = answer_chain.invoke({"input": q})["answer"]
                writer.writerow([q, answer])

        with JOBS_LOCK:
            JOBS[job_id].update(status="finished", download=f"/download/{job_id}", questions=len(questions))
    except Exception as exc:  # record failure instead of crashing the server
        with JOBS_LOCK:
            JOBS[job_id].update(status="failed", error=str(exc))


@app.post("/jobs/{pdf_id}")
async def start_job(pdf_id: str, background: BackgroundTasks):
    pdf_path = _pdf_path(pdf_id)
    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "running", "pdf_id": pdf_id}
    background.add_task(run_pipeline, job_id, pdf_path)
    return {"job_id": job_id, "status": "running"}


@app.get("/jobs/{job_id}")
async def job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown job_id")
        return dict(job)


@app.get("/download/{job_id}")
async def download(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(400, "Invalid job_id")
    path = OUTPUT_DIR / f"QA_{job_id}.csv"
    if not path.exists():
        raise HTTPException(404, "Result not ready or unknown job_id")
    return FileResponse(path, media_type="text/csv", filename=path.name)
