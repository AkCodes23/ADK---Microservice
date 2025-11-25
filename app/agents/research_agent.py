from app.core.agent import ADKAgent
from app.tools.search_tool import search
from app.tools.web_search_tool import web_search

# Initialize the research agent
agent = ADKAgent(
    name="researcher",
    instruction="""You are an expert research assistant. You can help with:
- Finding and synthesizing information
- Conducting thorough research on topics
- Providing well-sourced answers
- Analyzing and comparing information

Use search tools to find relevant information.""",
    description="Expert research assistant with search capabilities"
)

# Add tools
agent.add_tool(search)
agent.add_tool(web_search)

