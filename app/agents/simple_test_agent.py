from app.core.agent import ADKAgent

# Create a simple test agent WITHOUT tools to test basic functionality
agent = ADKAgent(
    name="simple_test",
    instruction="You are a helpful assistant. Answer questions concisely.",
    description="Simple test agent without tools"
)

# No tools added - testing basic Agent functionality
