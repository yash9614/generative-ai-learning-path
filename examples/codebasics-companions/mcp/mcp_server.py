"""Adapted from Codebasics MCP_wala_excercise solution.
Simple FastMCP server exposing a company policy resource and a weather tool.
"""
import os
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("HR_Ops_Server")


@mcp.resource("resource://internal/company_policy")
def get_policy() -> str:
    """Read and return the internal company policy document."""
    file_path = os.path.join(os.path.dirname(__file__), "data", "company_policy.txt")
    try:
        with open(file_path, "r") as f:
            return f.read()
    except FileNotFoundError:
        return "Error: Company policy file not found."


@mcp.tool()
def get_weather(location: str) -> str:
    """Fetch the current weather for a specific location."""
    location = location.lower()
    if "mumbai" in location:
        return "32°C and Sunny"
    if "vadodara" in location or "baroda" in location:
        return "34°C and Clear"
    if "pune" in location:
        return "28°C and Pleasant"
    return "25°C and Cloudy"


if __name__ == "__main__":
    mcp.run()
