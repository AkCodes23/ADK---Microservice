# Google ADK API Patterns

This document explains how to use the real Google ADK API patterns in this microservice.

## Single Agent Pattern

Use `LlmAgent` from `google.adk.agents` with tools:

```python
from google.adk.agents import LlmAgent
from google.adk.tools import google_search

agent = LlmAgent(
    name="search_assistant",
    model="gemini-2.0-flash-exp",
    instruction="You are a helpful assistant. Answer user questions using Google Search when needed.",
    description="An assistant that can search the web.",
    tools=[google_search]
)
```

**See:** [search_assistant_agent.py](file:///a:/Projects/ADK/app/agents/search_assistant_agent.py)

## Multi-Agent Coordinator Pattern

Create a hierarchy by using `sub_agents`:

```python
from google.adk.agents import LlmAgent

# Define sub-agents
greeter = LlmAgent(name="greeter", model="gemini-2.0-flash-exp", ...)
task_executor = LlmAgent(name="task_executor", model="gemini-2.0-flash-exp", ...)

# Create coordinator with sub-agents
coordinator = LlmAgent(
    name="coordinator",
    model="gemini-2.0-flash-exp",
    description="I coordinate greetings and tasks.",
    sub_agents=[greeter, task_executor]
)
```

**See:** [coordinator_agent.py](file:///a:/Projects/ADK/app/agents/coordinator_agent.py)

## Agent Wrapper (ADKAgent)

Our `ADKAgent` wrapper class handles both real ADK and mock mode:

```python
from app.core.agent import ADKAgent

# Automatically uses LlmAgent if google-adk is available
agent = ADKAgent(
    name="my_agent",
    model="gemini-2.0-flash-exp",
    instruction="You are a helpful assistant.",
    description="Description of the agent",
    tools=[...],
    sub_agents=[...]  # For multi-agent systems
)
```

## Available Google ADK Tools

When google-adk is installed, you can use:

- `google_search` - Google Search integration
- More tools available in `google.adk.tools`

## Agent Parameters

- **name** (required): Unique identifier for the agent
- **model** (required): Gemini model to use (e.g., "gemini-2.0-flash-exp")
- **instruction** (optional): System instruction for agent behavior
- **description** (optional): Human-readable description
- **tools** (optional): List of tool functions
- **sub_agents** (optional): List of sub-agents for coordination

## Examples in This Repository

1. **[search_assistant_agent.py](file:///a:/Projects/ADK/app/agents/search_assistant_agent.py)** - Single agent with google_search
2. **[coordinator_agent.py](file:///a:/Projects/ADK/app/agents/coordinator_agent.py)** - Multi-agent coordinator
3. **[research_agent.py](file:///a:/Projects/ADK/app/agents/research_agent.py)** - Research agent with custom tools
4. **[code_assistant_agent.py](file:///a:/Projects/ADK/app/agents/code_assistant_agent.py)** - Code assistant
5. **[data_analyst_agent.py](file:///a:/Projects/ADK/app/agents/data_analyst_agent.py)** - Data analyst

## Testing Your Agents

All agents are automatically discovered from `app/agents/*_agent.py` and exposed via the API.

Test with:
```bash
curl -X POST "http://localhost:8080/agents/search_assistant/run" \
  -H "Content-Type: application/json" \
  -d '{"input_text": "Search for latest AI news"}'
```
