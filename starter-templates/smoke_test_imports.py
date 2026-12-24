"""Smoke test: import every starter template's dependencies without API keys.

Checks that the imports used by starter-templates/*.py resolve on the installed
LangChain 1.x stack, and that legacy imports fail as expected (documenting the
langchain-classic migration). No network calls and no API keys are needed.

Run from the repo root:
    python starter-templates/smoke_test_imports.py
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

# Optional heavy training stack used only by starter 06 (GPU). Missing = skipped, not failed.
OPTIONAL_MODULES = {"torch", "datasets", "peft", "transformers", "trl", "bitsandbytes"}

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
            top = stmt.split()[1].split(".")[0]
            ok, err = try_import(stmt)
            if ok:
                record("PASS", f"{starter.name}: {stmt}")
            elif top in OPTIONAL_MODULES and err.startswith("ModuleNotFoundError"):
                record("SKIP", f"{starter.name}: {stmt}", "optional GPU dependency not installed")
            else:
                record("FAIL", f"{starter.name}: {stmt}", err)

        # Import the starter module itself (module-level code must not need real keys).
        spec = importlib.util.spec_from_file_location(starter.stem, starter)
        module = importlib.util.module_from_spec(spec)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spec.loader.exec_module(module)
            record("PASS", f"{starter.name}: module loads")
        except BaseException as e:  # noqa: BLE001
            record("FAIL", f"{starter.name}: module loads", f"{type(e).__name__}: {e}")

    for stmt in LEGACY_BROKEN:
        ok, _ = try_import(stmt)
        record("PASS" if not ok else "FAIL", f"legacy import is unavailable on LangChain 1.x: {stmt}")
    for stmt in LEGACY_REPLACEMENTS:
        ok, err = try_import(stmt)
        if ok:
            record("PASS", f"legacy replacement works: {stmt}")
        elif err.startswith("ModuleNotFoundError") and "langchain_classic" in err:
            record("SKIP", f"legacy replacement works: {stmt}", "langchain-classic not installed")
        else:
            record("FAIL", f"legacy replacement works: {stmt}", err)

    failed = sum(1 for s, _, _ in results if s == "FAIL")
    skipped = sum(1 for s, _, _ in results if s == "SKIP")
    passed = sum(1 for s, _, _ in results if s == "PASS")
    print(f"\n{passed} passed, {skipped} skipped, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

