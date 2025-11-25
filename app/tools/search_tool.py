from app.core.tools import tool

@tool(name="search")
def search(query: str) -> str:
    """
    Mock search tool.
    """
    return f"Results for query: {query}"
