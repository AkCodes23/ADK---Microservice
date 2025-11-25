import unittest
from app.core.agent import ADKAgent
from app.config import config

class TestADKAgent(unittest.TestCase):
    
    def setUp(self):
        """Set up test agent."""
        self.agent = ADKAgent(name="test_agent", model="gemini-pro")
    
    def test_agent_initialization(self):
        """Test agent is initialized correctly."""
        self.assertEqual(self.agent.name, "test_agent")
        self.assertIsNotNone(self.agent.model)
    
    def test_agent_run(self):
        """Test agent can run and return response."""
        response = self.agent.run("Hello, test!")
        self.assertIsInstance(response, str)
        self.assertGreater(len(response), 0)
    
    def test_agent_add_tool(self):
        """Test adding tools to agent."""
        def mock_tool(x):
            return x * 2
        
        initial_tool_count = len(self.agent.tools)
        self.agent.add_tool(mock_tool)
        self.assertEqual(len(self.agent.tools), initial_tool_count + 1)

if __name__ == '__main__':
    unittest.main()
