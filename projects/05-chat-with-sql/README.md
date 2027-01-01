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
