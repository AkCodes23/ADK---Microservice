"""
Example of a single agent using Google ADK with google_search tool.
"""
from app.core.agent import ADKAgent

# Try to import google_search from ADK
try:
    from google.adk.tools import google_search
    tools = [google_search]
except ImportError:
    # Fallback if ADK not available
    tools = []

# Create a search assistant agent following the ADK pattern
agent = ADKAgent(
    name="search_assistant",
    model="gemini-2.0-flash-exp",
    instruction="You are a helpful assistant. Answer user questions using Google Search when needed.",
    description="An assistant that can search the web using Google Search.",
    tools=tools
)
