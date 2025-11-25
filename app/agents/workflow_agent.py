"""
Example of a workflow/sequential agent that processes tasks in steps.
"""
from app.core.agent import ADKAgent

# Create a workflow agent that breaks down complex tasks
agent = ADKAgent(
    name="workflow",
    model="gemini-2.0-flash-exp",
    instruction="""You are a workflow orchestrator. When given a complex task:
1. Break it down into clear, sequential steps
2. Execute each step methodically
3. Track progress and dependencies
4. Provide clear status updates
5. Handle errors gracefully

Always explain your workflow plan before executing.""",
    description="Workflow orchestrator for complex multi-step tasks"
)
