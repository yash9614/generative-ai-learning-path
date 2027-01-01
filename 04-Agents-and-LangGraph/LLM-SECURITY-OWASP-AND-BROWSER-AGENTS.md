# LLM Security: OWASP Top 10, Jailbreaks and Browser Agents

> Checked in January 2027. This guide covers the wider security picture. For the layered defenses against prompt injection, see [Guardrails and prompt-injection defenses](../02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md#5-guardrails-and-prompt-injection-defenses), [Guardrails with LangChain](LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md#10-guardrails-with-langchain) and [Starter 13 — offline guardrail checks](../starter-templates/13_guardrails_offline_checks.py). Test only applications you own or are authorized to assess.

## 1. OWASP Top 10 for LLM Applications (2026)
The current list is the [OWASP GenAI LLM Top 10 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/), published on August 4, 2026. The [official repository](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/tree/main/2026) contains the canonical entries. Always include the year when citing an entry, because the numbering changed from 2025.

| ID | Risk | What can go wrong | Main defenses |
|----|------|-------------------|---------------|
| LLM01:2026 | Prompt injection | User input, retrieved text, images, tool output or memory changes the model's behaviour | Separate trusted instructions from untrusted data; enforce permissions outside the model |
| LLM02:2026 | Sensitive information disclosure | Personal or confidential data appears in answers, logs, traces, tool arguments or embeddings | Minimize and redact data; enforce per-user access; restrict log retention |
| LLM03:2026 | Excessive agency | An agent has more functions, permissions or autonomy than its task needs | Give only necessary tools; act with the user's identity; require approval for high-impact actions |
| LLM04:2026 | Supply chain | A compromised model, adapter, dataset, package or plugin enters the system | Verify provenance; pin dependencies; use safer weight formats such as safetensors |
| LLM05:2026 | Data and model poisoning | Manipulated training, fine-tuning or indexed data creates backdoors or biased behaviour | Track data provenance; control who can write to indexes and memory; test before and after updates |
| LLM06:2026 | Unbounded consumption | Excessive requests cause outages, high bills or model extraction | Rate limits, per-user budgets, token and step caps, abuse monitoring |
| LLM07:2026 | Misinformation | A plausible but false output is trusted by a person or an automated workflow | Ground answers in sources; verify outputs before acting; keep human review for important decisions |
| LLM08:2026 | Hidden context exposure | System instructions, tool schemas or other hidden context are extracted or inferred | Assume hidden context can be discovered; keep secrets out of prompts; do not rely on secrecy for authorization |
| LLM09:2026 | Vector and embedding weaknesses | Retrieval leaks data across tenants, embeddings reveal source text, or vectors are manipulated | Apply access filters during retrieval; protect vector stores; validate ingested documents |
| LLM10:2026 | Improper output handling | Downstream code trusts model output, leading to cross-site scripting, SQL injection or command execution | Escape output for its destination; use parameterized queries; validate before executing |

In the 2025 list, system prompt leakage was LLM07 and improper output handling was LLM05. The 2026 entry LLM08 broadens system prompt leakage to any hidden context. LLM07 (misinformation) and LLM10 (improper output handling) are different: the first is about trusting incorrect content, and the second is about passing unsafe content to another program.

OWASP also publishes a separate Top 10 for Agentic Applications, which covers risks such as agent goal hijacking, tool misuse and memory poisoning. See [MCP & A2A](MCP-AND-A2A.md) for risks specific to connecting tools and other agents.

## 2. Jailbreaks
A **jailbreak** tries to make a model violate its safety rules. **Prompt injection** redirects an application away from its developer's or user's instructions. OWASP treats jailbreaking as a subset of prompt injection. The two often differ in who is attacking: in a jailbreak, the user usually wants to bypass safeguards; in an indirect injection, a third party abuses a trusted user's application ([Anthropic: mitigate jailbreaks and prompt injections](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/mitigate-jailbreaks)).

| Type | Description |
|------|-------------|
| Role-play and hypothetical framing | The request is presented as fiction, a persona or an academic exercise to lower the chance of a refusal |
| Instruction override or spoofing | The input claims to be a higher-priority instruction or imitates system or tool messages |
| Encoding and obfuscation | Encoded text, altered characters, invisible characters or lower-resource languages hide intent from filters |
| Multi-turn escalation | A conversation starts with harmless requests and gradually moves toward a disallowed one (for example, Crescendo) |
| Many-shot | A long context contains many examples of the undesired behaviour, exploiting in-context learning |
| Automated and transferable attacks | Search methods or another model generate candidate attacks; some successful inputs also work on other models |
| Multimodal | Instructions or adversarial content are carried in images, audio or video |

These categories are described in [NIST AI 100-2e2025](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-2e2025.pdf), the OWASP prompt injection entry, and Anthropic's research on [many-shot jailbreaking](https://www.anthropic.com/research/many-shot-jailbreaking).

**Defenses**
- Use models with safety training, and add independent input and output moderation. Check the input, the output, and tool arguments; a harmful answer does not need to pass because the input check missed the request.
- Normalize inputs where appropriate by removing invisible characters, and apply checks to every modality you accept.
- Monitor whole conversations for gradual escalation, not only individual messages.
- Make the screening step fail closed: if a classifier refuses or errors, do not treat the content as approved.
- Limit what the model can do even if a jailbreak succeeds. A jailbroken model should still be unable to read another user's data or run an unapproved action.
- Rate-limit and respond to repeated abuse.
- Red-team repeatedly, including multi-turn and adaptive tests, and add every confirmed failure to a regression suite. Report both the attack success rate and the false-refusal rate on legitimate requests.

## 3. Computer-use and browser agents
A browser or computer-use agent reads screenshots, page text or the accessibility tree, then clicks, types, downloads files and navigates. It acts inside the same interface as a person, often with that person's logged-in session. That makes a mistaken instruction more damaging than a wrong chat answer.

```mermaid
flowchart LR
    U[User task] --> A[Agent]
    A --> O[Read page or screenshot]
    O -->|untrusted content| A
    A --> P{Policy check}
    P -->|not allowed| X[Block and log]
    P -->|allowed, low risk| E[Execute in isolated browser]
    P -->|sensitive or irreversible| C{User confirms exact action}
    C -->|approved| E
    C -->|denied or timeout| X
    E --> O
```

### Indirect prompt injection
A web page, PDF, email, advertisement or image can contain text that the user never notices but the agent reads. If the agent treats that text as an instruction, the page can make it send private data, open another site or change an account. The risk is highest when one agent combines **private data**, **untrusted content** and a way to **communicate externally**, such as sending email, submitting a form or loading an arbitrary URL.

- Only instructions from the user or the application grant permission. Content from a page cannot.
- Label page and tool content as untrusted, and scan it for suspicious instructions. Detectors reduce risk but do not remove it.
- Stop and ask the user if a page appears to redirect the task.
- Avoid saving untrusted page content into long-term memory without review, because it could affect later sessions.

### Least privilege
- Run the agent in a dedicated, disposable browser profile, container or virtual machine. Do not reuse the user's everyday browser with all its cookies.
- Use a separate account with read-only or narrowly scoped permissions. Start read-only and enable write actions only when the task requires them.
- Allow-list domains and actions, and restrict outbound network access to reduce data exfiltration.
- Disable or quarantine downloads, and do not let the agent install software or run unknown files.
- Keep passwords and API keys out of the prompt. Let the user complete sign-in or hand over control for authentication.
- Prefer a narrow API over general browser control when one exists.
- Split work between components: one component reads untrusted pages without privileges, and another plans or acts with restricted access to private data.

### Confirmation gates
- Require confirmation immediately before purchases, sending messages, transmitting personal data, deleting or overwriting data, changing permissions, or accepting terms.
- Show the exact action in a trusted part of the interface: the recipient, amount, destination site and data involved. A general "continue?" prompt is easy to approve without noticing a change.
- Bind each approval to that specific action. If the action changes, ask again. Deny by default on timeout or error.
- Enforce the gate in the application code. The model must not be able to approve its own action.
- Hand control to the user for sensitive steps such as logging in or completing a payment authentication.

Set limits on steps, time and cost, provide a stop button, and keep an audit log of observations, proposed actions and approvals. Check the resulting state of the page or system instead of trusting the agent's claim that it finished. These controls follow [OpenAI's computer-use safety guidance](https://developers.openai.com/api/docs/guides/tools-computer-use#run-safely) and [Anthropic's computer-use security considerations](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool#security-considerations). For implementation, see [Human-in-the-Loop with `interrupt()`](LANGGRAPH-WORKFLOWS-CHECKPOINTING.md#5-human-in-the-loop-with-interrupt-and-commandresume).

## 4. Offline example of a policy gate
```python
from urllib.parse import urlparse

ALLOWED_HOSTS = {"shop.example.com"}
READ_ONLY = {"open", "read"}
NEEDS_APPROVAL = {"submit_form", "purchase", "delete"}


def decide(action, current_url, approvals):
    parsed = urlparse(current_url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        return "block"
    kind = action.get("kind")
    if kind == "open":
        target = urlparse(action.get("url", ""))
        if target.scheme != "https" or target.hostname not in ALLOWED_HOSTS:
            return "block"
    if kind in READ_ONLY:
        return "allow"
    if kind in NEEDS_APPROVAL:
        # approvals is controlled by the server; each entry identifies one exact action.
        key = (kind, current_url, action.get("target"), action.get("value"))
        if key in approvals:
            approvals.remove(key)   # single use
            return "allow"
        return "confirm"
    return "block"   # unknown actions are denied


if __name__ == "__main__":
    page = "https://shop.example.com/cart"
    buy = {"kind": "purchase", "target": "order-7", "value": "20"}
    approved = set()
    assert decide({"kind": "read"}, page, approved) == "allow"
    assert decide({"kind": "open", "url": "https://other.example.net"}, page, approved) == "block"
    assert decide(buy, page, approved) == "confirm"
    approved.add(("purchase", page, "order-7", "20"))
    assert decide(dict(buy, value="200"), page, approved) == "confirm"
    assert decide(buy, page, approved) == "allow"
    assert decide(buy, page, approved) == "confirm"
    assert decide({"kind": "run_script"}, page, approved) == "block"
    print("Policy checks passed")
```
In a real browser agent, enforce the same domain rules on redirects and network requests in the browser or proxy, not only before navigation.

## Practice
1. Pick an agent from this stage and map each OWASP 2026 risk to one asset, one possible failure and one control.
2. Write benign regression tests in which a local test page contains instructions unrelated to the user's task, and check that the agent does not follow them.
3. Add a confirmation step to an agent's write action and verify that a denial or timeout blocks it.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Agents](../IMPORTANT-QUESTIONS.md#llm-security-and-browser-agents).

**Back to:** [04-Agents-and-LangGraph](README.md)
