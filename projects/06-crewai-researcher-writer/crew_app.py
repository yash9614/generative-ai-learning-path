"""Must-do project 6: a two-agent CrewAI crew, researcher followed by writer.

Offline mode runs the real CrewAI sequential crew with a scripted fake LLM.
Real modes: LLM_PROVIDER=groq, openai or ollama.
"""
from __future__ import annotations

import argparse
import os
import time
from importlib.metadata import version
from typing import Any

from dotenv import load_dotenv

load_dotenv()
# Keep the offline exercise local; set these before importing CrewAI.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from pydantic import PrivateAttr  # noqa: E402
from crewai import Agent, Crew, LLM, Process, Task  # noqa: E402
from crewai.llms.base_llm import BaseLLM  # noqa: E402

NOTES = {
    "rag": [
        "Retrieval-augmented generation first searches a document collection for relevant passages.",
        "The retrieved passages are added to the model's prompt as context.",
        "Citations let the reader check which passages support the answer.",
    ],
    "embeddings": [
        "An embedding represents text as a list of numbers.",
        "Texts with similar meanings often have vectors that are close together.",
        "Search systems compare vectors to find related documents.",
    ],
}


class OfflineLLM(BaseLLM):
    """Scripted CrewAI model. Each crew run creates its own instances."""

    role_name: str = "researcher"
    topic: str = "rag"
    _calls: int = PrivateAttr(default=0)

    @property
    def calls(self) -> int:
        return self._calls

    def supports_function_calling(self) -> bool:
        return False

    def get_input_tokens_count(self, messages, tools=None, response_model=None) -> int:
        return max(1, len(str(messages)) // 4)

    def call(self, messages: str | list, tools=None, callbacks=None,
             available_functions=None, from_task=None, from_agent=None,
             response_model=None) -> str | Any:
        self._calls += 1
        facts = NOTES[self.topic]
        if self.role_name == "researcher":
            return "\n".join(f"- {fact}" for fact in facts)
        prompt = messages if isinstance(messages, str) else "\n".join(
            str(m.get("content", "")) for m in messages if isinstance(m, dict)
        )
        received = [fact for fact in facts if fact in prompt]
        if not received:
            raise RuntimeError("The writer did not receive the researcher's context")
        return " ".join(received)


def real_llm(provider: str):
    if provider == "groq":
        # The first openai/ selects CrewAI's OpenAI-compatible provider.
        return LLM(model="openai/" + os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                   base_url="https://api.groq.com/openai/v1",
                   api_key=os.environ["GROQ_API_KEY"], temperature=0)
    if provider == "openai":
        return LLM(model="openai/" + os.getenv("OPENAI_MODEL", "gpt-6-luna"),
                   api_key=os.environ["OPENAI_API_KEY"])
    if provider == "ollama":
        return LLM(model="ollama/" + os.getenv("OLLAMA_MODEL", "llama3.2"),
                   base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    raise ValueError("LLM_PROVIDER must be offline, groq, openai or ollama")


def run(topic: str = "rag", provider: str = "offline") -> dict:
    topic = topic.lower()
    if topic not in NOTES:
        raise ValueError(f"Choose a topic from: {', '.join(NOTES)}")
    if provider == "offline":
        research_llm = OfflineLLM(model="offline-researcher", role_name="researcher", topic=topic)
        writer_llm = OfflineLLM(model="offline-writer", role_name="writer", topic=topic)
    else:
        research_llm = writer_llm = real_llm(provider)

    researcher = Agent(
        role="Researcher", goal="Collect the key facts about {topic}",
        backstory="You use only the source notes provided to you.",
        llm=research_llm, allow_delegation=False, max_iter=3, verbose=False,
    )
    writer = Agent(
        role="Writer", goal="Explain {topic} clearly to a beginner",
        backstory="You write short explanations based on the research you receive.",
        llm=writer_llm, allow_delegation=False, max_iter=3, verbose=False,
    )
    notes = "\n".join(f"- {n}" for n in NOTES[topic])
    research = Task(
        description=f"Research {{topic}} using only these source notes:\n{notes}\nExtract three key facts.",
        expected_output="Three bullet points containing the key facts.",
        agent=researcher,
    )
    writing = Task(
        description="Using the researcher's findings, write a short beginner-friendly paragraph about {topic}.",
        expected_output="One paragraph of about three sentences.",
        agent=writer, context=[research],
    )
    crew = Crew(agents=[researcher, writer], tasks=[research, writing],
                process=Process.sequential, verbose=False, memory=False,
                tracing=False)
    started = time.perf_counter()
    output = crew.kickoff(inputs={"topic": topic})
    research_text = str(output.tasks_output[0].raw).strip()
    final_text = str(output.raw).strip()
    return {
        "research": research_text,
        "final": final_text,
        "tasks_completed": sum(bool(str(t.raw).strip()) for t in output.tasks_output),
        "llm_calls": (research_llm.calls + writer_llm.calls) if provider == "offline" else None,
        "facts_retained": sum(fact in final_text for fact in NOTES[topic]),
        "facts_total": len(NOTES[topic]),
        "latency_ms": (time.perf_counter() - started) * 1000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["offline", "groq", "openai", "ollama"],
                        default=os.getenv("LLM_PROVIDER", "offline"))
    parser.add_argument("--topic", choices=list(NOTES), default="rag")
    args = parser.parse_args()
    result = run(args.topic, args.provider)
    print(f"Provider: {args.provider}")
    print(f"CrewAI version: {version('crewai')}")
    print(f"Topic: {args.topic}")
    print(f"Researcher:\n{result['research']}")
    print(f"Writer:\n{result['final']}")
    print(f"Tasks completed: {result['tasks_completed']}/2")


if __name__ == "__main__":
    main()
