from app.core.agent import ADKAgent
from app.tools.calculator_tool import calculator

# Initialize a data analysis agent
agent = ADKAgent(
    name="data_analyst",
    instruction="""You are a data analysis expert. You can help with:
- Statistical calculations and analysis
- Data interpretation
- Finding patterns and insights
- Mathematical computations
- Creating data summaries

Use the calculator tool for precise computations.""",
    description="Data analysis expert with calculation capabilities"
)

# Add calculator tool
agent.add_tool(calculator)

