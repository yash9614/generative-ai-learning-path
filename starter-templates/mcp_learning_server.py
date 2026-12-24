"""A small MCP server exposing tools, a resource, a resource template and a prompt.

Run over stdio (the client launches this file as a subprocess):
    python mcp_learning_server.py
"""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("learning-notes")

NOTES = {
    "langgraph": "LangGraph models agents as graphs with state, nodes and edges.",
    "mcp": "MCP standardizes how AI apps connect to tools, resources and prompts.",
    "pgvector": "pgvector adds vector similarity search to PostgreSQL.",
}


@mcp.tool()
def search_notes(query: str) -> list[str]:
    """Search the learning notes and return matching note ids."""
    q = query.lower()
    return [k for k, v in NOTES.items() if q in k or q in v.lower()]


@mcp.tool()
def add_note(note_id: str, text: str) -> str:
    """Add or replace a note."""
    NOTES[note_id] = text
    return f"saved {note_id}"


@mcp.resource("notes://index")
def notes_index() -> str:
    """List all note ids (application-controlled read-only data)."""
    return "\n".join(sorted(NOTES))


@mcp.resource("notes://{note_id}")
def read_note(note_id: str) -> str:
    """Resource template: read one note by id."""
    return NOTES.get(note_id, f"no note named {note_id}")


@mcp.prompt()
def quiz_me(topic: str) -> str:
    """User-controlled prompt template for quizzing on a topic."""
    return f"Ask me three interview questions about {topic}, one at a time."


if __name__ == "__main__":
    mcp.run()  # stdio transport by default
