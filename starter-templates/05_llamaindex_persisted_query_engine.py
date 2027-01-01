"""
Starter 05 - LlamaIndex persisted index + query engine with sources.

Adapted from generative-ai-mastery/Materials: LlamaIndex_demo.ipynb, financial-stock-llama-index_/.
Pattern: index offline once -> persist -> reload -> query many times, printing source nodes.
Financial-news extra: derive ticker/date metadata from filenames like
"2023-04-03-NVDA-BZ$141cfc5c.html" so queries can be filtered per stock.

Usage:
    pip install llama-index llama-index-llms-openai llama-index-embeddings-openai python-dotenv
    cp .env.example .env   # add OPENAI_API_KEY
    python 05_llamaindex_persisted_query_engine.py ./data --query "What is LlamaIndex?"
    python 05_llamaindex_persisted_query_engine.py ./articles --financial --ticker NVDA \
        --query "Write a short outlook for NVDA including risks."
"""
from __future__ import annotations

import argparse
import re
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

load_dotenv()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")  # override in .env

STORAGE_DIR = "./storage"
FIN_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})-([A-Z]+)-")


def financial_metadata(file_path: str) -> dict:
    """Extract date and ticker from financial-news filenames."""
    m = FIN_NAME.match(Path(file_path).name)
    return {"date": m.group(1), "ticker": m.group(2)} if m else {}


def build_or_load_index(data_dir: Path, financial: bool, rebuild: bool) -> VectorStoreIndex:
    storage = Path(STORAGE_DIR)
    if storage.exists() and not rebuild:
        ctx = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
        return load_index_from_storage(ctx)

    reader = SimpleDirectoryReader(
        input_dir=str(data_dir),
        recursive=True,
        file_metadata=financial_metadata if financial else None,
    )
    docs = [d for d in reader.load_data() if d.text and len(d.text.strip()) > 200]
    if not docs:
        raise SystemExit(f"No usable documents found in {data_dir}")
    index = VectorStoreIndex.from_documents(docs)
    index.storage_context.persist(persist_dir=STORAGE_DIR)
    print(f"Indexed {len(docs)} documents and persisted to {STORAGE_DIR}")
    return index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--query", required=True)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--financial", action="store_true", help="Parse ticker/date from filenames")
    parser.add_argument("--ticker", help="Restrict retrieval to one ticker (requires --financial)")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    Settings.llm = OpenAI(model=OPENAI_MODEL, reasoning_effort="none",
                          additional_kwargs={"temperature": 0.2})
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    Settings.chunk_size = 1024

    index = build_or_load_index(args.data_dir, args.financial, args.rebuild)

    kwargs = {"similarity_top_k": args.top_k}
    if args.ticker:
        kwargs["filters"] = MetadataFilters(
            filters=[MetadataFilter(key="ticker", value=args.ticker.upper())]
        )
    engine = index.as_query_engine(**kwargs)

    response = engine.query(args.query)
    print("\nAnswer:\n", response)
    print("\nSources:")
    for node in response.source_nodes:
        meta = node.node.metadata
        label = meta.get("file_name") or meta.get("file_path", "unknown")
        score = f"{node.score:.3f}" if node.score is not None else "n/a"
        print(f"- {label} (score {score})")


if __name__ == "__main__":
    main()
