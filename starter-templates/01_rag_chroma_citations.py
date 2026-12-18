"""
Starter 01 - LCEL RAG with Chroma persistence and source citations.

Adapted from generative-ai-mastery/Materials: 1.Chroma_DB_demo.ipynb, RAG-Demo/, RAG-gemini/.
Modernized: current package imports, LCEL retrieval chain, persisted index reused across runs,
same embedding model for indexing and querying, citations from metadata.

Usage:
    pip install langchain langchain-openai langchain-chroma langchain-community pypdf python-dotenv
    cp .env.example .env   # add OPENAI_API_KEY
    python 01_rag_chroma_citations.py ./docs            # index (first run) + interactive Q&A
    python 01_rag_chroma_citations.py ./docs --reindex  # rebuild the index
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()  # reads OPENAI_API_KEY from .env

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


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG over a folder of documents")
    parser.add_argument("folder", type=Path, help="Folder containing PDF/TXT/MD files")
    parser.add_argument("--reindex", action="store_true", help="Rebuild the persisted index")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve")
    args = parser.parse_args()

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    store = get_vectorstore(args.folder, embeddings, reindex=args.reindex)
    retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": args.k})

    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{input}")])
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    rag_chain = create_retrieval_chain(retriever, create_stuff_documents_chain(llm, prompt))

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
