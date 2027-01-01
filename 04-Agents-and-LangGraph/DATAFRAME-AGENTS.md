# DataFrame Agents: Ask Questions About Pandas Data in Natural Language

> Source inspiration: `generative-ai-mastery/Materials/Multi_dataframe_Agents.ipynb` from [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials).

---

## Idea

A **pandas DataFrame agent** lets an LLM answer questions about tabular data by **writing and executing Python/pandas code**, instead of pasting the whole table into the prompt. The reference shows the agent working on a **single** DataFrame and on **multiple** DataFrames at once.

```
Question ("How many people are older than 23?")
   → LLM writes pandas code
   → code runs in a Python execution environment
   → result (observation) goes back to the LLM
   → final answer
```

## Reference Pattern

```python
import pandas as pd
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI
import os

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

df = pd.read_csv("https://raw.githubusercontent.com/adamerose/datasets/master/titanic.csv")
llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0, reasoning_effort="none")

# Single DataFrame
agent = create_pandas_dataframe_agent(llm, df, verbose=True, allow_dangerous_code=True)
print(agent.invoke("How many rows are there?"))
print(agent.invoke("How many people have more than 23 age?"))

# Multiple DataFrames: pass a list; the agent sees them as df1, df2, ...
df1 = df.copy()
df1["age"] = df1["age"].fillna(df1["age"].mean())
agent = create_pandas_dataframe_agent(llm, [df, df1], verbose=True, allow_dangerous_code=True)
print(agent.invoke("How many rows in the age column are different?"))

df2 = df1.copy()
df2["Age_Multiplied"] = df1["age"] * 2
agent = create_pandas_dataframe_agent(llm, [df, df1, df2], verbose=True, allow_dangerous_code=True)
print(agent.invoke("Are the number of columns the same in all the dataframes?"))
```

Use `verbose=True` to see the generated code and intermediate steps — essential for debugging wrong answers.

## Security: `allow_dangerous_code=True`

The flag exists because the agent **executes LLM-generated Python**. Risks:
- Malicious instructions in the question or in the data (prompt injection) could trigger harmful code (file access, network calls, deletion).
- Bugs in generated code can modify your DataFrames.

Mitigations: run in a sandbox/container, use copies or read-only data, restrict available operations, validate outputs, and never expose such an agent directly to untrusted users without isolation.

## When to Use What

| Approach | Good for | Limits |
|----------|----------|--------|
| Put table in prompt | Tiny tables | Token limits, arithmetic errors |
| DataFrame agent | Ad-hoc analysis, multiple tables, computed answers | Code execution risk, nondeterministic code |
| Text-to-SQL agent | Data in databases | SQL injection / destructive queries — use read-only credentials |

## Practice
1. Load a CSV and ask 5 questions; inspect generated code with `verbose=True`.
2. Compare two DataFrames with a multi-DataFrame agent.
3. Ask an ambiguous question and see how the agent interprets it; improve by clarifying column meanings.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Agents & LangGraph](../IMPORTANT-QUESTIONS.md#4-agents--langgraph).

**Back to:** [04-Agents-and-LangGraph](README.md)
