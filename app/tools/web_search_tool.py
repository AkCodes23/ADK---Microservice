from app.core.tools import tool
import requests
from typing import Optional

@tool(name="web_search")
def web_search(query: str, num_results: int = 5) -> str:
    """
    Mock web search tool. In production, integrate with Google Search API or similar.
    
    Args:
        query: Search query
        num_results: Number of results to return
        
    Returns:
        Search results as formatted string
    """
    # This is a mock implementation
    # In production, you would integrate with:
    # - Google Custom Search API
    # - Bing Search API  
    # - SerpAPI, etc.
    
    return f"""[MOCK] Search results for: "{query}"
    
1. Example Result 1 - {query} explanation
2. Example Result 2 - More about {query}
3. Example Result 3 - {query} tutorial
4. Example Result 4 - {query} best practices
5. Example Result 5 - Advanced {query} techniques

Note: This is a mock search tool. Configure with real search API for production use."""
