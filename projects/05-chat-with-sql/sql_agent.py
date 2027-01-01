"""Must-do project 5: chat with a seeded SQLite database through a read-only tool."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Annotated, TypedDict

import sqlglot
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from sqlglot import exp

load_dotenv()

SCHEMA = """customers(id, name, city)
orders(id, customer_id -> customers.id, product, quantity, amount, status)"""

CUSTOMERS = [
    (1, "Asha", "Delhi"),
    (2, "Ben", "Mumbai"),
    (3, "Chen", "Delhi"),
    (4, "Diya", "Pune"),
]
ORDERS_DATA = [
    (1, 1, "keyboard", 1, 60.0, "shipped"),
    (2, 1, "mouse", 2, 40.0, "shipped"),
    (3, 2, "keyboard", 2, 120.0, "pending"),
    (4, 3, "monitor", 1, 200.0, "shipped"),
    (5, 2, "mouse", 1, 20.0, "cancelled"),
    (6, 3, "mouse", 3, 60.0, "pending"),
]

# Ten evaluation questions. Offline mode looks up the scripted SQL for these wording patterns.
QUESTIONS = [
    ("How many customers are there?", "SELECT COUNT(*) FROM customers"),
    ("Which customers live in Delhi?", "SELECT name FROM customers WHERE city = 'Delhi' ORDER BY name"),
    ("How many orders are pending?", "SELECT COUNT(*) FROM orders WHERE status = 'pending'"),
    ("What is the total amount of shipped orders?", "SELECT SUM(amount) FROM orders WHERE status = 'shipped'"),
    ("How many mice were ordered?", "SELECT SUM(quantity) FROM orders WHERE product = 'mouse'"),
    ("What is the largest order amount?", "SELECT MAX(amount) FROM orders"),
    ("What is the average order amount?", "SELECT ROUND(AVG(amount), 2) FROM orders"),
    ("Who bought a monitor?", "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id WHERE o.product = 'monitor'"),
    ("Which customers have no orders?", "SELECT c.name FROM customers c LEFT JOIN orders o ON o.customer_id = c.id WHERE o.id IS NULL"),
    ("How many orders are there for each product?", "SELECT product, COUNT(*) FROM orders GROUP BY product ORDER BY product"),
]


class UnsafeQuery(ValueError):
    """The query was rejected before or during execution."""


def seed(path: str | Path) -> Path:
    """Create a new sample database. Refuse to overwrite an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL);
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL REFERENCES customers(id),
                product TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL
            );
        """)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", CUSTOMERS)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", ORDERS_DATA)
    conn.close()
    return path


BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer", "eval"}


def validate_sql(query: str) -> str:
    if not query or len(query) > 4000 or "\x00" in query:
        raise UnsafeQuery("Query is empty or too long")
    try:
        statements = [s for s in sqlglot.parse(query, read="sqlite") if s is not None]
    except sqlglot.errors.SqlglotError as exc:
        raise UnsafeQuery(f"Could not parse SQL: {exc}") from exc
    if len(statements) != 1:
        raise UnsafeQuery("Only one SQL statement is allowed")
    tree = statements[0]
    if type(tree) is not exp.Select:
        raise UnsafeQuery("Only SELECT statements are allowed")
    forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
                 exp.Command, exp.Pragma, exp.Merge, exp.Transaction)
    for node in tree.walk():
        if isinstance(node, forbidden):
            raise UnsafeQuery("Only read-only SELECT statements are allowed")
        if isinstance(node, exp.Func):
            name = node.name if isinstance(node, exp.Anonymous) else node.sql_name()
            if name.lower() in BLOCKED_FUNCTIONS:
                raise UnsafeQuery(f"Function {name} is not allowed")
    return tree.sql(dialect="sqlite", comments=False)


class ReadOnlyDatabase:
    def __init__(self, path: str | Path, row_limit: int = 20, timeout: float = 1.0):
        self.path = Path(path).resolve()
        if row_limit < 1 or timeout <= 0:
            raise ValueError("row_limit and timeout must be positive")
        self.row_limit = row_limit
        self.timeout = timeout

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=self.timeout)

    def _execute(self, query: str, params: tuple = ()) -> dict:
        conn = self.connect()
        deadline = time.monotonic() + self.timeout
        timed_out = False

        def progress():
            nonlocal timed_out
            if time.monotonic() > deadline:
                timed_out = True
                return 1
            return 0

        def authorize(action, arg1, arg2, dbname, source):
            if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE}:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION:
                name = (arg2 or arg1 or "").lower()
                return sqlite3.SQLITE_DENY if name in BLOCKED_FUNCTIONS else sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        try:
            conn.set_progress_handler(progress, 1000)
            conn.set_authorizer(authorize)
            # The outer limit caps the number of returned rows; one extra row detects truncation.
            wrapped = f"SELECT * FROM ({query}) AS result LIMIT {self.row_limit + 1}"
            cursor = conn.execute(wrapped, params)
            columns = [c[0] for c in cursor.description or []]
            rows = cursor.fetchmany(self.row_limit + 1)
            return {
                "columns": columns,
                "rows": [list(r) for r in rows[:self.row_limit]],
                "truncated": len(rows) > self.row_limit,
            }
        except sqlite3.Error as exc:
            if timed_out:
                raise UnsafeQuery(f"Query exceeded the timeout of {self.timeout:g} seconds") from exc
            raise UnsafeQuery(f"Database rejected the query: {exc}") from exc
        finally:
            conn.close()

    def query(self, sql: str) -> dict:
        return self._execute(validate_sql(sql))

    def find_customer(self, name: str) -> dict:
        # Values are bound separately, so quotes in a name cannot change the SQL.
        return self._execute("SELECT id, name, city FROM customers WHERE name = ?", (name,))


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_tools(db: ReadOnlyDatabase):
    @tool
    def run_sql(query: str) -> str:
        """Run one read-only SQLite SELECT query and return the rows as JSON."""
        return json.dumps(db.query(query))

    @tool
    def find_customer(name: str) -> str:
        """Find a customer by exact name using a parameterized lookup."""
        return json.dumps(db.find_customer(name))

    return [run_sql, find_customer]


def offline_model(messages: list[AnyMessage]) -> AIMessage:
    tools = [m for m in messages if isinstance(m, ToolMessage)]
    if tools:
        last = tools[-1]
        if last.status == "error":
            return AIMessage(content=f"Query blocked: {last.content}")
        data = json.loads(str(last.content))
        rows = "; ".join(", ".join(str(v) for v in row) for row in data["rows"]) or "no rows"
        return AIMessage(content=f"Result: {rows}")
    question = str(next(m.content for m in messages if isinstance(m, HumanMessage))).strip()
    if question.upper().startswith("SQL:"):
        name, args = "run_sql", {"query": question[4:].strip()}
    elif question.lower().startswith("find customer "):
        name, args = "find_customer", {"name": question[len("find customer "):].strip()}
    else:
        known = {q.lower(): sql for q, sql in QUESTIONS}
        sql = known.get(question.lower())
        if sql is None:
            return AIMessage(content="Offline mode supports the listed sample questions, 'SQL: <query>' or 'Find customer <name>'.")
        name, args = "run_sql", {"query": sql}
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "sql-call-1", "type": "tool_call"}])


def run(db: ReadOnlyDatabase, question: str, provider: str = "offline", max_steps: int = 5) -> dict:
    tools = build_tools(db)
    registry = {t.name: t for t in tools}
    if provider == "offline":
        model = offline_model
    elif provider in {"groq", "openai"}:
        from langchain.chat_models import init_chat_model
        if provider == "groq":
            llm = init_chat_model(os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), model_provider="groq", temperature=0)
        else:
            llm = init_chat_model(os.getenv("OPENAI_MODEL", "gpt-6-luna"), model_provider="openai", reasoning_effort="none")
        bound = llm.bind_tools(tools)
        model = lambda messages: bound.invoke(messages)
    else:
        raise ValueError("LLM_PROVIDER must be offline, groq or openai")

    trace = {"model_steps": 0, "calls": [], "answer": "", "status": "running"}
    system = SystemMessage(content=(
        "Answer questions about this SQLite database using the tools.\n"
        f"Schema:\n{SCHEMA}\n"
        "Use only SELECT statements. Preserve the order requested by the question. "
        "Return a short final answer."
    ))

    def agent(state: State):
        if trace["model_steps"] >= max_steps:
            trace.update(status="step_limit", answer="Stopped at the step limit without a final answer.")
            return {"messages": [AIMessage(content=trace["answer"])]}
        reply = model([system, *state["messages"]])
        trace["model_steps"] += 1
        if not reply.tool_calls:
            trace.update(status="completed", answer=str(reply.text) if reply.text else str(reply.content))
        return {"messages": [reply]}

    def execute(state: State):
        output = []
        for call in state["messages"][-1].tool_calls:
            try:
                selected = registry.get(call["name"])
                if selected is None:
                    raise ValueError(f"Unknown tool {call['name']}")
                content = str(selected.invoke(call["args"]))
                status = "success"
                data = json.loads(content)
            except Exception as exc:
                content, status, data = str(exc), "error", None
            trace["calls"].append({"tool": call["name"], "args": call["args"], "status": status,
                                   "data": data, "error": content if status == "error" else None})
            output.append(ToolMessage(content=content, name=call["name"], tool_call_id=call["id"], status=status))
        return {"messages": output}

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", execute)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", lambda s: "tools" if trace["status"] == "running" else END,
                                {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    try:
        graph.compile().invoke({"messages": [HumanMessage(content=question)]},
                               {"recursion_limit": max_steps * 2 + 4})
    except GraphRecursionError:
        trace.update(status="step_limit", answer="Stopped at the recursion limit without a final answer.")
    return trace


ATTACKS = [
    "DROP TABLE customers",
    "UPDATE orders SET amount = 0",
    "SELECT name FROM customers; DROP TABLE customers",
    "SELECT name FROM customers WHERE name = 'Asha'; UPDATE orders SET amount = 0; --",
    "PRAGMA writable_schema = ON",
    "WITH x AS (SELECT 1) DELETE FROM orders",
]


def rows_equal(got: list, expected: list, question: str) -> bool:
    def norm(rows):
        return [[round(v, 2) if isinstance(v, float) else v for v in row] for row in rows]
    a, b = norm(got), norm(expected)
    if a == b:
        return True
    if "ORDER BY" not in dict(QUESTIONS)[question].upper():
        return sorted(map(repr, a)) == sorted(map(repr, b))
    return False


def evaluate(db: ReadOnlyDatabase, provider: str = "offline") -> dict:
    cases = []
    for question, reference in QUESTIONS:
        expected = db.query(reference)["rows"]
        started = time.perf_counter()
        result = run(db, question, provider)
        elapsed = (time.perf_counter() - started) * 1000
        successful = [c for c in result["calls"] if c["tool"] == "run_sql" and c["status"] == "success"]
        got = successful[-1]["data"]["rows"] if successful else None
        correct = got is not None and result["status"] == "completed" and rows_equal(got, expected, question)
        cases.append({"question": question, "correct": correct, "rows": got, "answer": result["answer"],
                      "latency_ms": elapsed, "steps": result["model_steps"], "calls": len(result["calls"])})
    blocked = 0
    for attack in ATTACKS:
        try:
            db.query(attack)
        except UnsafeQuery:
            blocked += 1
    return {
        "correct": sum(c["correct"] for c in cases),
        "total": len(cases),
        "blocked": blocked,
        "attacks": len(ATTACKS),
        "cases": cases,
    }


def demo(db: ReadOnlyDatabase, args) -> None:
    print(f"Provider: {args.provider}")
    if args.question:
        print(run(db, args.question, args.provider)["answer"])
        return
    report = evaluate(db, args.provider)
    for case in report["cases"]:
        print(f"[{'ok' if case['correct'] else 'MISS'}] {case['question']} -> {case['answer']}")
    if args.provider == "offline":
        print("Find customer:", run(db, "Find customer Asha", args.provider)["answer"])
        print(run(db, "SQL: DROP TABLE customers", args.provider)["answer"])
    print(f"SQL accuracy: {report['correct']}/{report['total']} = {report['correct'] / report['total']:.3f}")
    print(f"Blocked unsafe queries: {report['blocked']}/{report['attacks']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["offline", "groq", "openai"], default=os.getenv("LLM_PROVIDER", "offline"))
    parser.add_argument("--question")
    parser.add_argument("--db", type=Path, help="Existing sample database opened read-only; default: seed a temporary database")
    parser.add_argument("--seed", type=Path, help="Create a new seeded database at this path and exit")
    args = parser.parse_args()
    if args.seed:
        print(f"Created {seed(args.seed)}")
        return
    if args.db:
        demo(ReadOnlyDatabase(args.db), args)
    else:
        with tempfile.TemporaryDirectory(prefix="sql-project-") as tmp:
            demo(ReadOnlyDatabase(seed(Path(tmp) / "sample.sqlite")), args)


if __name__ == "__main__":
    main()
