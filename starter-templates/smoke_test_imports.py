"""Smoke test: import every starter template's dependencies without API keys.

Checks that the imports used by starter-templates/*.py resolve on the installed
LangChain 1.x stack, and that legacy imports fail as expected (documenting the
langchain-classic migration). No network calls and no API keys are needed.

Run from the repo root (after `uv sync --all-extras` for a full run):
    uv run python starter-templates/smoke_test_imports.py

If an optional extra from pyproject.toml is not installed, imports that need it are
reported as SKIP with "skipped (install extra X)" instead of failures.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import pathlib
import sys
import warnings

HERE = pathlib.Path(__file__).resolve().parent
STARTERS = sorted(p for p in HERE.glob("[0-9][0-9]_*.py"))

# Top-level module -> optional extra in pyproject.toml that provides it.
# Missing = SKIP "skipped (install extra X)", not a failure.
MODULE_EXTRA = {
    "langchain_openai": "core", "langchain_groq": "core", "openai": "core",
    "langchain_classic": "core", "langsmith": "core", "groq": "core",
    "langchain_text_splitters": "rag", "langchain_chroma": "rag", "langchain_community": "rag",
    "langchain_huggingface": "rag", "langchain_postgres": "rag", "chromadb": "rag",
    "faiss": "rag", "pypdf": "rag", "sentence_transformers": "rag", "psycopg": "rag",
    "llama_index": "rag",
    "fastapi": "ui", "uvicorn": "ui", "chainlit": "ui", "aiogram": "ui",
    "crewai": "agents", "agents": "agents",
    "mcp": "mcp", "langchain_mcp_adapters": "mcp",
    "ragas": "eval",
    "pymupdf": "parsing", "pdfplumber": "parsing",
    "qdrant_client": "multimodal",
    "torch": "finetune", "datasets": "finetune", "peft": "finetune",
    "transformers": "finetune", "trl": "finetune", "bitsandbytes": "finetune", "accelerate": "finetune",
}

# Install name -> import name, for the extra availability check.
EXTRA_PACKAGES = {
    "core": ["langchain-openai", "langchain-groq", "openai", "langchain-classic", "langsmith"],
    "rag": ["langchain-text-splitters", "langchain-chroma", "langchain-community", "langchain-huggingface",
            "langchain-postgres", "chromadb", "faiss-cpu", "pypdf", "sentence-transformers", "psycopg", "llama-index"],
    "ui": ["fastapi", "uvicorn", "chainlit", "aiogram"],
    "agents": ["crewai", "openai-agents"],
    "mcp": ["mcp", "langchain-mcp-adapters"],
    "eval": ["ragas"],
    "parsing": ["pymupdf", "pdfplumber"],
    "multimodal": ["qdrant-client", "langchain-qdrant", "sentence-transformers"],
    "gemini": ["google-genai", "langchain-google-genai"],
    "integrations": ["langchain-experimental", "mem0ai", "llama-index-embeddings-huggingface", "langgraph-checkpoint-mongodb"],
    "queues": ["redis", "rq"],
    "local": ["ollama"],
    "voice": ["SpeechRecognition", "websockets"],
    "web": ["streamlit", "flask"],
    "finetune": ["torch", "transformers", "datasets", "peft", "trl", "bitsandbytes", "accelerate"],
}
IMPORT_NAME = {"faiss-cpu": "faiss", "openai-agents": "agents",
               "sentence-transformers": "sentence_transformers",
               "google-genai": "google.genai", "mem0ai": "mem0",
               "llama-index-embeddings-huggingface": "llama_index.embeddings.huggingface",
               "langgraph-checkpoint-mongodb": "langgraph.checkpoint.mongodb",
               "SpeechRecognition": "speech_recognition"}


def missing_module(err: str) -> str | None:
    """Top-level module name from a ModuleNotFoundError message, if any."""
    marker = "No module named '"
    if marker not in err:
        return None
    return err.split(marker, 1)[1].split("'", 1)[0].split(".")[0]


def skip_or_fail(err: str, what: str) -> None:
    mod = missing_module(err) if err.startswith("ModuleNotFoundError") else None
    extra = MODULE_EXTRA.get(mod) if mod else None
    if extra:
        record("SKIP", what, f"skipped (install extra {extra}): {mod} not installed")
    elif mod == "docling":
        record("SKIP", what, "skipped (optional; install docling separately): docling not installed")
    elif mod == "deepeval":
        record("SKIP", what, "skipped (install with: uv run --with deepeval==4.3.7): deepeval not installed")
    else:
        record("FAIL", what, err)

# Imports that must NOT work on LangChain 1.x (they moved to langchain-classic).
LEGACY_BROKEN = [
    "from langchain.chains import create_retrieval_chain",
    "from langchain.chains.combine_documents import create_stuff_documents_chain",
    "from langchain.chains.summarize import load_summarize_chain",
]
LEGACY_REPLACEMENTS = [
    "from langchain_classic.chains import create_retrieval_chain",
    "from langchain_classic.chains.combine_documents import create_stuff_documents_chain",
    "from langchain_classic.chains.summarize import load_summarize_chain",
]

results: list[tuple[str, str, str]] = []


def record(status: str, what: str, detail: str = "") -> None:
    results.append((status, what, detail))
    print(f"[{status}] {what}" + (f" - {detail}" if detail else ""))


def imports_in(path: pathlib.Path) -> list[str]:
    """Return import statements (as source text) found anywhere in the file, including inside functions."""
    tree = ast.parse(path.read_text(), filename=str(path))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.append(ast.unparse(node))
    return out


def try_import(stmt: str) -> tuple[bool, str]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(stmt, {})
        return True, ""
    except SystemExit as e:  # e.g. missing env var at import time
        return False, f"SystemExit: {e}"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def main() -> int:
    # Starter 04 exits at import if TELEGRAM_BOT_TOKEN is missing; a dummy value avoids that.
    os.environ.setdefault("TELEGRAM_BOT_TOKEN", "smoke-test-dummy-token")
    os.environ.setdefault("OPENAI_API_KEY", "smoke-test-dummy-key")

    for starter in STARTERS:
        for stmt in imports_in(starter):
            ok, err = try_import(stmt)
            if ok:
                record("PASS", f"{starter.name}: {stmt}")
            else:
                skip_or_fail(err, f"{starter.name}: {stmt}")

        # Import the starter module itself (module-level code must not need real keys).
        spec = importlib.util.spec_from_file_location(starter.stem, starter)
        module = importlib.util.module_from_spec(spec)
        # dataclasses looks the module up in sys.modules while the class is created.
        sys.modules[starter.stem] = module
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spec.loader.exec_module(module)
            record("PASS", f"{starter.name}: module loads")
        except BaseException as e:  # noqa: BLE001
            skip_or_fail(f"{type(e).__name__}: {e}", f"{starter.name}: module loads")

    for stmt in LEGACY_BROKEN:
        ok, _ = try_import(stmt)
        record("PASS" if not ok else "FAIL", f"legacy import is unavailable on LangChain 1.x: {stmt}")
    for stmt in LEGACY_REPLACEMENTS:
        ok, err = try_import(stmt)
        if ok:
            record("PASS", f"legacy replacement works: {stmt}")
        else:
            skip_or_fail(err, f"legacy replacement works: {stmt}")

    # MCP demo: the package must be importable and expose the 1.x FastMCP API the demo uses.
    ok, err = try_import("from mcp.server.fastmcp import FastMCP")
    if ok:
        record("PASS", "MCP demo: from mcp.server.fastmcp import FastMCP")
    else:
        skip_or_fail(err, "MCP demo: from mcp.server.fastmcp import FastMCP")
    for name in ("mcp_learning_server.py", "mcp_learning_client.py"):
        path = HERE / name
        try:
            compile(path.read_text(), str(path), "exec")
            record("PASS", f"{name}: compiles")
        except SyntaxError as e:
            record("FAIL", f"{name}: compiles", str(e))

    # Deployment API: compile only (importing it would load embedding models).
    dep = HERE.parent / "05-Advanced-Projects" / "deployment" / "rag_api.py"
    try:
        compile(dep.read_text(), str(dep), "exec")
        record("PASS", "deployment/rag_api.py: compiles")
    except (OSError, SyntaxError) as e:
        record("FAIL", "deployment/rag_api.py: compiles", str(e))

    print("\nExtras available:")

    def installed(d):
        try:
            return importlib.util.find_spec(IMPORT_NAME.get(d, d.replace("-", "_"))) is not None
        except ModuleNotFoundError:
            return False

    for extra, dists in EXTRA_PACKAGES.items():
        missing = [d for d in dists if not installed(d)]
        if missing:
            print(f"  {extra}: not installed ({', '.join(missing)}) -> uv sync --extra {extra}")
        else:
            print(f"  {extra}: installed")

    failed = sum(1 for s, _, _ in results if s == "FAIL")
    skipped = sum(1 for s, _, _ in results if s == "SKIP")
    passed = sum(1 for s, _, _ in results if s == "PASS")
    print(f"\n{passed} passed, {skipped} skipped, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

