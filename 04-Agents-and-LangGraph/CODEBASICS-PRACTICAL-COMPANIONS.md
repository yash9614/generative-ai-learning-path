# Codebasics Practical Companions

Hands-on materials from the Codebasics GenAI / Agentic AI course (see [yash9614/bode_casics_aigen](https://github.com/yash9614/bode_casics_aigen)) that complement the notes in this learning path.

These are **practical companions**, not replacements. Use the progressive notebooks and exercises for hands-on practice, then return to the deeper production notes in this path and the companion [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path).

---

## 1. LangGraph Crash Course (Highest Value)

**Location in Codebasics dump:** `langgraph-crash-course-main/`

Clean, progressive, runnable notebooks that map well to Stage 4:

| Notebook / File | Topic | Recommended After |
|-----------------|-------|-------------------|
| `1_simple_graph.ipynb` | State, nodes, edges, simple invoke | Foundations of LangGraph |
| `2_graph_with_condition.ipynb` | Conditional edges | Basic graph |
| `3_chatbot.ipynb` | Chatbot node | Conditional routing |
| `4_tool_call.ipynb` | Tool calling basics | Chatbot |
| `5_tool_call_agent.ipynb` | Full ReAct-style agent | Tool calling |
| `6_memory.ipynb` | Memory / checkpointer | Agent |
| `7_langsmith_tracing.ipynb` | LangSmith tracing | Memory |
| `8_HITL.py` | Interrupt + resume for approvals | Memory + tools |

**How to use:**
1. Clone or browse the notebooks in `bode_casics_aigen`.
2. Work through them in order (especially 1–5 and 8).
3. Adapt the HITL pattern to your own tools (the stock-buying example is a good starting point).
4. Then deepen with the LangGraph mechanics notes in this path and the agentic path.

**Adapted clean examples** (keys from environment, Groq-friendly where possible) live in [`examples/codebasics-companions/langgraph/`](../../examples/codebasics-companions/langgraph/):

- `01_simple_graph.py`
- `02_conditional_edges.py`
- `04_tool_call.py`
- `05_tool_agent.py`
- `06_memory.py`
- `08_hitl_approval.py`

Start with these for a key-free-friendly hands-on track.

---

## 2. CrewAI Crash Course (Optional)

**Location:** `Gen_AI_CrewAI_Crash_Course/`

Progression:
- Email agent → agent with tools → full crew → YAML config → memory
- Includes a `marketing-crew` example

Useful as a short optional module after you are comfortable with LangGraph. CrewAI stays secondary to LangGraph in both learning paths.

---

## 3. MCP Exercise (Starter Before Industrial Practices)

**Location:** `MCP_wala_excercise/` (and its `solution/`)

Simple FastMCP server + client that exposes:
- A read-only resource (company policy)
- A tool (weather)

**How to use:**
1. Complete the exercise (or study the solution).
2. Then move to the industrial MCP practices and production patterns in the agentic-ai-learning-path (`07-mcp-integration/`).

An adapted starter (stdio server + client) is included in [`examples/codebasics-companions/mcp/`](../../examples/codebasics-companions/mcp/).

---

## 4. End-to-End Project Patterns

High-signal project shapes from the Codebasics materials:

| Project | Location | What to borrow |
|---------|----------|----------------|
| **HR Assist** | `GenAI_Project3_Resources/` | MCP server for HR tools (onboarding), domain framing, Claude Desktop client pattern |
| **Travel Assistant** | `Assignment_Travel_Assistant/` | Multi-step agent for travel planning |
| **Leave Management** | `GenAI_Leave_Management_APP/` | Business workflow + approval patterns |
| **Finance / Metadata Filtering** | Various `GenAI_*_Resources` | Metadata filters, domain RAG examples |

**Recommended incorporation:**
- Use the domain framing and tool design from HR Assist or Travel Assistant when building the priority projects in the agentic path (support-ticket triage) or your own portfolio pieces.
- Prefer LangGraph + FastAPI + Docker + evaluation over pure notebook demos for final projects.
- Simplified skeletons:
  - HR Assist: [`examples/codebasics-companions/hr-assist-skeleton/`](../../examples/codebasics-companions/hr-assist-skeleton/) (MCP server + agent outline)
  - Travel Assistant: [`examples/codebasics-companions/travel-assistant-skeleton/`](../../examples/codebasics-companions/travel-assistant-skeleton/)

---

## 5. Other Useful Materials

- **Practice rooms** (`python_practice_room`, `nlp_practice_room`, etc.): Good for building the “read → plan → code → verify” habit. Pure ML/DL rooms are lower priority for a GenAI/agentic path.
- **Streamlit deployment guide** (`STREAMLIT_CLOUD_DEPLOYMENT_GUIDE.md`): Complements the Chainlit/Telegram starters already in this path.
- **Key parameters, Chroma intro, metadata filtering resources**: Useful reference when implementing production RAG.

---

## Recommended Order of Incorporation

1. Work through the **LangGraph crash course** notebooks (1–5 + HITL) or the adapted `.py` files in `examples/codebasics-companions/langgraph/`.
2. Build a small agent using the patterns, then add memory and a simple interrupt.
3. Complete the **MCP exercise** as a starter.
4. Study one full project pattern (HR Assist or Travel Assistant) for domain framing and extend the skeletons.
5. Return to the deeper notes in this path and the agentic path for production concerns (evaluation, durable checkpoints, security, observability).
6. Optionally explore the CrewAI crash course.

---

## Licensing Note

The Codebasics materials are used here as practical companions for learning. Respect the original course and repository terms when redistributing or adapting substantial portions.

**Back to:** [04 - Agents and LangGraph](README.md) · [Main learning path](../README.md)
