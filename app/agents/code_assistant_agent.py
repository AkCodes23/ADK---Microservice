from app.core.agent import ADKAgent
from app.tools.file_tool import read_file, write_file, list_directory

# Initialize a code assistant agent
agent = ADKAgent(
    name="code_assistant",
    instruction="""You are an expert programming assistant. You can help with:
- Writing and reviewing code
- Debugging issues
- Explaining code concepts
- Reading and analyzing files
- Suggesting improvements

Always provide clear, well-documented code with explanations.""",
    description="Programming assistant with file operation capabilities"
)

# Add file operation tools
agent.add_tool(read_file)
agent.add_tool(write_file)
agent.add_tool(list_directory)

