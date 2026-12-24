# CrewAI: Agents, Tasks, Crews, Processes and Flows

> Short guide so the Stage 5 "Multi-agent (CrewAI)" topic has hands-on material. Compare with LangGraph in [LangChain Agents, Middleware & Deep Agents §11](../04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md#11-crewai-vs-langgraph).

Verified with `crewai==1.15.54` (crew construction and tools run offline; `kickoff` needs a model API key).

---

## 1. Core concepts

| Concept | Meaning |
|---------|---------|
| **Agent** | Role + goal + backstory, with an LLM and optional tools |
| **Task** | A unit of work with a description, expected output, assigned agent, and optional context from other tasks |
| **Crew** | Agents + tasks executed with a process |
| **Process** | `sequential` (tasks in order) or `hierarchical` (a manager agent delegates) |
| **Tool** | Python function the agent can call |
| **Flow** | Event-driven orchestration (`@start`, `@listen`, `@router`) connecting steps or crews |

```mermaid
flowchart LR
    U[Input topic] --> C[Crew]
    C --> A1[Researcher agent<br/>+ search tool] --> T1[Research task]
    T1 -->|context| T2[Writing task] --> A2[Writer agent]
    T2 --> O[Final output]
```

## 2. Groq LLM configuration

CrewAI has native providers (OpenAI, Anthropic, Gemini, ...). Groq can be used through its **OpenAI-compatible endpoint** without extra packages, or with the `groq/` prefix after installing `crewai[litellm]`.

```python
import os
from crewai import LLM

llm = LLM(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0.2,
)
# With crewai[litellm] installed: LLM(model="groq/openai/gpt-oss-20b")
```

## 3. A Two-Agent Sequential Crew

```python
import os
os.environ.setdefault("GROQ_API_KEY", "dummy")
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool

llm = LLM(model="openai/gpt-oss-20b", base_url="https://api.groq.com/openai/v1", api_key=os.environ["GROQ_API_KEY"], temperature=0.2)  # Groq via its OpenAI-compatible API

NOTES = {"rag": "RAG retrieves chunks and passes them to the LLM as context."}

@tool("search_notes")
def search_notes(query: str) -> str:
    """Search course notes for a keyword."""
    return " ".join(v for k, v in NOTES.items() if k in query.lower()) or "no match"

researcher = Agent(role="Researcher", goal="Collect accurate facts about {topic}",
                   backstory="You check sources before writing.", tools=[search_notes], llm=llm, verbose=False)
writer = Agent(role="Technical writer", goal="Write a short, clear explanation of {topic}",
               backstory="You write for junior engineers.", llm=llm, verbose=False)

research = Task(description="Find key facts about {topic}.", expected_output="Bullet list of facts", agent=researcher)
write = Task(description="Using the research, write a 150-word explanation of {topic}.",
             expected_output="A 150-word explanation", agent=writer, context=[research])

crew = Crew(agents=[researcher, writer], tasks=[research, write], process=Process.sequential, verbose=False)
print("crew built:", [a.role for a in crew.agents], [t.agent.role for t in crew.tasks], crew.process)
print("tool:", search_notes.run("rag"))
# result = crew.kickoff(inputs={"topic": "RAG"})   # needs a real GROQ_API_KEY
```

`{topic}` placeholders are filled from `crew.kickoff(inputs={"topic": "RAG"})`. `context=[research]` passes the research task's output to the writer.

## 4. Flows

```python
from crewai.flow.flow import Flow, listen, start

class ContentFlow(Flow):
    @start()
    def gather(self):
        return {"topic": "RAG"}

    @listen(gather)
    def write(self, data):
        return f"draft about {data['topic']}"

print(ContentFlow().kickoff())
```

Use crews for role-based collaboration; use flows to orchestrate multiple steps/crews with state and branching.

## 5. Best Practices

- Give each agent a narrow role and clear expected outputs.
- Use structured outputs (`output_pydantic` / `output_json` on tasks) when downstream code consumes results.
- Limit tools per agent; validate tool inputs.
- Add guardrails on tasks for critical outputs; log and evaluate results.
- Prefer LangGraph when you need fine-grained control, checkpointing, or complex branching.

## Practice
1. Build the researcher → writer crew with Groq and run it on two topics.
2. Add a reviewer agent and compare sequential vs hierarchical process.
3. Wrap the crew in a flow that routes low-quality drafts back for revision.

**Back to:** [05-Advanced-Projects](README.md) · [Main README](../README.md)

