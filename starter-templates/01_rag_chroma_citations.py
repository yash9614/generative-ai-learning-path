"""
Starter 01 - LCEL RAG with Chroma persistence and source citations.

Adapted from generative-ai-mastery/Materials: 1.Chroma_DB_demo.ipynb, RAG-Demo/, RAG-gemini/.
Modernized: current package imports, pure LCEL retrieval chain (works on LangChain 1.x, where
`langchain.chains` no longer exists), persisted index reused across runs,
same embedding model for indexing and querying, citations from metadata.

Legacy note: `create_retrieval_chain` / `create_stuff_documents_chain` moved to the
`langchain-classic` package in LangChain 1.x. Prefer the LCEL version below.

Usage:
    pip install langchain langchain-openai langchain-groq langchain-chroma langchain-community \
        langchain-huggingface sentence-transformers pypdf python-dotenv
    cp .env.example .env   # add GROQ_API_KEY (default) or OPENAI_API_KEY with --provider openai
    python 01_rag_chroma_citations.py ./docs            # index (first run) + interactive Q&A
    python 01_rag_chroma_citations.py ./docs --reindex  # rebuild the index
"""
from __future__ import annotations

import argparse
import shutil
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()  # reads OPENAI_API_KEY from .env
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")  # override in .env

PERSIST_DIR = "./chroma_db"
COLLECTION = "learning_rag"

SYSTEM_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use ONLY the retrieved context to answer the question. "
    "If the answer is not in the context, say that you don't know. "
    "Cite sources inline like [source, page].\n\n{context}"
)


def load_documents(folder: Path):
    """Load PDFs and text/markdown files; drop empty documents (e.g. image-only PDF pages)."""
    docs = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif path.suffix.lower() in {".txt", ".md"}:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
    return [d for d in docs if d.page_content.strip()]


def get_vectorstore(folder: Path, embeddings, reindex: bool = False) -> Chroma:
    """Build the index once and persist it; reuse it on later runs (index offline, query online)."""
    persist = Path(PERSIST_DIR)
    if reindex and persist.exists():
        shutil.rmtree(persist)

    if persist.exists():
        # Reload with the SAME embedding model that was used for indexing.
        return Chroma(
            collection_name=COLLECTION,
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings,
        )

    docs = load_documents(folder)
    if not docs:
        raise SystemExit(f"No readable .pdf/.txt/.md documents found in {folder}")

    # split_documents keeps metadata such as 'source' and 'page' -> needed for citations
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=PERSIST_DIR,
    )
    print(f"Indexed {len(chunks)} chunks from {len(docs)} documents.")
    return store


def format_sources(docs) -> str:
    seen, lines = set(), []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page")
        label = f"{src}, page {page + 1}" if isinstance(page, int) else src
        if label not in seen:
            seen.add(label)
            lines.append(f"- {label}")
    return "\n".join(lines) or "- (no sources)"


def format_docs(docs) -> str:
    """Stuff retrieved chunks into one context string, labelling each with its source."""
    parts = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page")
        label = f"{src}, page {page + 1}" if isinstance(page, int) else src
        parts.append(f"[{label}]\n{d.page_content}")
    return "\n\n".join(parts)


def get_models(provider: str):
    """Return (chat model, embeddings). Groq + local Hugging Face embeddings by default."""
    if provider == "openai":
        return ChatOpenAI(model=OPENAI_MODEL, temperature=0, reasoning_effort="none"), OpenAIEmbeddings(model="text-embedding-3-small")
    from langchain_groq import ChatGroq
    from langchain_huggingface import HuggingFaceEmbeddings
    return (ChatGroq(model="openai/gpt-oss-20b", temperature=0),
            HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))


def build_rag_chain(retriever, prompt, llm):
    """LCEL equivalent of create_retrieval_chain(retriever, create_stuff_documents_chain(llm, prompt)).

    Input:  {"input": question}
    Output: {"input": question, "context": [Document, ...], "answer": str}
    """
    answer = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
        | prompt
        | llm
        | StrOutputParser()
    )
    return RunnableParallel(
        context=RunnableLambda(lambda x: x["input"]) | retriever,
        input=RunnableLambda(lambda x: x["input"]),
    ) | RunnablePassthrough.assign(answer=answer)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG over a folder of documents")
    parser.add_argument("--provider", choices=["groq", "openai"], default="groq",
                        help="groq = ChatGroq + local HF embeddings (default); openai = OpenAI")
    parser.add_argument("folder", type=Path, help="Folder containing PDF/TXT/MD files")
    parser.add_argument("--reindex", action="store_true", help="Rebuild the persisted index")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve")
    args = parser.parse_args()

    llm, embeddings = get_models(args.provider)
    store = get_vectorstore(args.folder, embeddings, reindex=args.reindex)
    retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": args.k})

    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{input}")])
    rag_chain = build_rag_chain(retriever, prompt, llm)

    print("Ask a question (empty line to quit).")
    while True:
        question = input("\n> ").strip()
        if not question or question.lower() in {"exit", "quit"}:
            break
        result = rag_chain.invoke({"input": question})
        print("\nAnswer:", result["answer"])
        print("\nSources:\n" + format_sources(result["context"]))


if __name__ == "__main__":
    main()
