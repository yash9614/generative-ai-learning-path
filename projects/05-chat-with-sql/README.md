# Project 5 — Chat with SQL

**Tier: Core.** Starter for [must-do project 5](../../MUST-DO-PROJECTS.md#5-chat-with-sql).

A tool-calling LangGraph agent over a seeded SQLite database of customers and orders. `run_sql` accepts one SELECT statement checked with sqlglot; `find_customer` demonstrates a parameterized lookup. Every read opens the database with `mode=ro`, returns at most 20 rows by default and stops queries after one second. The default run seeds a temporary database and removes it afterwards.

## Run

Run commands from the repository root. Windows PowerShell users can use the same `uv run` commands.

```bash
uv run --extra projects python projects/05-chat-with-sql/sql_agent.py
uv run --extra projects pytest projects/05-chat-with-sql -p no:cacheprovider --disable-warnings
make run-project-5
```

`LLM_PROVIDER=offline` is the default and needs no API key. Use `--provider groq` or `--provider openai`, or set `LLM_PROVIDER`. The model id comes from `GROQ_MODEL` or `OPENAI_MODEL`.

```powershell
$env:LLM_PROVIDER = "groq"
uv run --extra projects python projects/05-chat-with-sql/sql_agent.py
Remove-Item Env:LLM_PROVIDER
```

On Bash, prefix the command with `LLM_PROVIDER=groq`.

## Expected offline output

```text
Provider: offline
[ok] How many customers are there? -> Result: 4
[ok] Which customers live in Delhi? -> Result: Asha; Chen
[ok] How many orders are pending? -> Result: 2
[ok] What is the total amount of shipped orders? -> Result: 300.0
[ok] How many mice were ordered? -> Result: 6
[ok] What is the largest order amount? -> Result: 200.0
[ok] What is the average order amount? -> Result: 83.33
[ok] Who bought a monitor? -> Result: Chen
[ok] Which customers have no orders? -> Result: Diya
[ok] How many orders are there for each product? -> Result: keyboard, 2; monitor, 1; mouse, 3
Find customer: Result: 1, Asha, Delhi
Query blocked: Only SELECT statements are allowed
SQL accuracy: 10/10 = 1.000
Blocked unsafe queries: 6/6
```

## Options

```bash
uv run --extra projects python projects/05-chat-with-sql/sql_agent.py --question "Who bought a monitor?"
uv run --extra projects python projects/05-chat-with-sql/sql_agent.py --seed projects/05-chat-with-sql/sample.sqlite
uv run --extra projects python projects/05-chat-with-sql/sql_agent.py --db projects/05-chat-with-sql/sample.sqlite
```

In offline mode, a question starting with `SQL: ` sends that SQL directly to the tool, and `Find customer <name>` uses the parameterized lookup. SQLite is a local file, so this project does not need Docker Compose.

## What to measure

- Execution accuracy: whether the last successful SQL tool result matches the reference rows for each of the 10 questions.
- Blocked unsafe queries.
- Model steps, tool calls, latency and cost.

## Results

Latency depends on the machine. Record your own values in the empty row; use the offline row to confirm that the pipeline works, and compare real models on the same inputs.

| Run | SQL accuracy | Unsafe queries blocked | Model steps | Tool calls | Avg latency (ms) |
| --- | --- | --- | --- | --- | --- |
| Offline baseline | 10/10 = 1.000 | 6/6 | 20 | 10 | 6.641 |
| Your run |  |  |  |  |  |

Offline mode maps the sample questions to scripted SQL, so 10/10 checks the pipeline rather than a model's SQL-writing ability.

## Definition of Done

- [ ] The agent answers natural-language questions through tools, and DROP, UPDATE, stacked statements and injection attempts are blocked without changing the database.
- [ ] Runs offline with no API key, and the tests in this folder pass.
- [ ] Measured the items under "What to measure" and recorded at least one metric in the Results table.
- [ ] No shared global state: each run, session or app instance owns its mutable data.
- [ ] Screenshot saved: the terminal showing the 10 question results, a blocked DROP statement, and the passing SQL safety tests.

## Extension: sales-analyst text-to-SQL (optional)

This extension turns the starter into a small analytics assistant over a multi-table database. It is inspired by the design of [anay-singh-gh/AI-Sales-Data-Analyst-Agent](https://github.com/anay-singh-gh/AI-Sales-Data-Analyst-Agent), a beginner text-to-SQL agent on a Postgres sales database (vendors, employees, products, inventory, customers, orders, payments, returns) using Groq `openai/gpt-oss-120b`. That repo has no license, so borrow the ideas and write your own code.

What that agent does, and what to improve:

| Piece in the reference agent | Keep | Improve |
|---|---|---|
| Hand-written schema description in the prompt, including views and business notes (currency, generated columns, status values) | Business notes help the model | Build the table and column list by introspection so it cannot drift, and keep the notes on top |
| Keyword blocklist that allows one SELECT/WITH | Layered checks | This starter already parses SQL with sqlglot; keep the parser, and add a database-side read-only role on Postgres |
| Read-only transaction with a 15 s statement timeout | Yes | Enforce the row limit in code (wrap the query in an outer `LIMIT`), not only in the prompt |
| Failed SQL and its database error sent back to the model, up to 2 retries | Yes | Re-run the full validation on every retry, and log each attempt |
| Conversation history for follow-ups such as "which of those has the highest revenue?" | Yes, including the previous SQL | Keep history per session, never in module globals |
| Refusal token for off-topic questions | Yes | Measure refusal accuracy on off-topic questions |
| Second LLM call that decides whether to draw a chart and which columns to use | Optional | Check the chosen columns exist and suit the chart type; fall back to the table |
| 12 mocked unit tests for validation and control flow | Yes | Add a labelled evaluation set (below) |

Build order:
1. Load a multi-table SQLite or Postgres database with at least 5 related tables and one view. Use synthetic data only.
2. Generate the schema prompt from introspection plus short business notes.
3. Ask the model for one SQL statement, validate it with sqlglot, run it read-only with a timeout and a code-enforced row limit.
4. On a database error, retry with the error message, at most twice, validating each retry.
5. Add per-session history so follow-up questions work.
6. Refuse off-topic questions.
7. Optional: chart generation and a FastAPI endpoint.

Evaluation set: write 20–30 labelled questions with reference results, spread across easy (filters, counts), medium (joins, GROUP BY, dates) and hard (nested queries, follow-ups), plus 5 off-topic questions and 5 unsafe-SQL attempts.

| Metric | What it measures |
|---|---|
| Execution accuracy | Returned rows match the reference result (ignore row order unless the question asks for an order) |
| Valid-SQL rate | Share of questions where a query ran without error after retries |
| Retry rescue rate | Failures fixed by the error-feedback retry |
| Refusal accuracy | Off-topic questions refused, on-topic questions not refused |
| Unsafe queries blocked | Unsafe attempts blocked, with the database unchanged |
| Latency and cost | Per question, by model |

Success criteria:
- [ ] Execution accuracy, valid-SQL rate, refusal accuracy and blocked unsafe queries are recorded for at least one real model run (for example Groq `openai/gpt-oss-120b` or `openai/gpt-oss-20b`). Offline scripted runs only prove the pipeline works.
- [ ] Every retry goes through the same validation as the first attempt.
- [ ] The row limit and timeout are enforced in code.
- [ ] Two sessions running at the same time never see each other's history.
- [ ] Results are broken down by difficulty, with at least three wrong answers explained.

## Safe by default

Open the database read-only and pass values as query parameters. Never build SQL by joining user input into the statement.

```python
import sqlite3
from pathlib import Path

def find_customer(db_path: Path, name: str):
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return conn.execute(
            "SELECT id, name, city FROM customers WHERE name = ? LIMIT 20",
            (name,),
        ).fetchall()
    finally:
        conn.close()
```

See `ReadOnlyDatabase` and `validate_sql` in [sql_agent.py](sql_agent.py). A SQLite authorizer provides an additional check on read operations.

## Files

[sql_agent.py](sql_agent.py), [test_project5.py](test_project5.py)
