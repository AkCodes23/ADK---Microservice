"""
Example of a multi-agent system with coordinator pattern.
This demonstrates how to create a hierarchy of agents using sub_agents.
"""
from app.core.agent import ADKAgent

# Define individual sub-agents
greeter = ADKAgent(
    name="greeter",
    model="gemini-2.0-flash-exp",
    instruction="You are a friendly greeter. Welcome users warmly and professionally.",
    description="Handles greeting and welcoming users."
)

task_executor = ADKAgent(
    name="task_executor",
    model="gemini-2.0-flash-exp",
    instruction="You are a task execution specialist. Break down tasks and execute them efficiently.",
    description="Executes tasks and provides detailed responses."
)

# Create coordinator agent with sub-agents
agent = ADKAgent(
    name="coordinator",
    model="gemini-2.0-flash-exp",
    instruction="You are a coordinator. Delegate tasks to the greeter or task executor based on user needs.",
    description="I coordinate greetings and tasks by delegating to specialized agents.",
    sub_agents=[greeter, task_executor]
)
