"""MCP client: launches the server over stdio, lists capabilities and calls them."""
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).with_name("mcp_learning_server.py")


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])

            result = await session.call_tool("search_notes", {"query": "vector"})
            print("search_notes:", [c.text for c in result.content])

            resources = await session.list_resources()
            print("resources:", [str(r.uri) for r in resources.resources])

            templates = await session.list_resource_templates()
            print("templates:", [t.uriTemplate for t in templates.resourceTemplates])

            note = await session.read_resource("notes://langgraph")
            print("notes://langgraph:", note.contents[0].text)

            prompts = await session.list_prompts()
            print("prompts:", [p.name for p in prompts.prompts])
            quiz = await session.get_prompt("quiz_me", {"topic": "MCP"})
            print("quiz_me:", quiz.messages[0].content.text)


if __name__ == "__main__":
    asyncio.run(main())
