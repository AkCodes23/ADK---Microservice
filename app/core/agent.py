from typing import List, Callable, Any, Optional
from app.config import config
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

# Try to import google-adk, fall back to mock if unavailable
try:
    from google.adk import Agent
    from google.adk.tools import google_search
    ADK_AVAILABLE = True
    logger.info("Google ADK package loaded successfully")
except ImportError:
    ADK_AVAILABLE = False
    logger.warning("Google ADK package not available. Running in mock mode.")
    # Mock classes for when ADK is not available
    class Agent:
        pass


class ADKAgent:
    """
    A wrapper class for Google ADK Agents to standardize their interface.
    Supports both real ADK (using LlmAgent/Agent) and mock mode for development/testing.
    """
    def __init__(
        self, 
        name: str, 
        model: str = None,
        instruction: Optional[str] = None,
        description: Optional[str] = None,
        tools: List[Any] = None,
        sub_agents: List[Any] = None
    ):
        self.name = name
        self.model = model or config.DEFAULT_MODEL
        self.instruction = instruction
        self.description = description or f"Agent {name}"
        self.tools = tools or []
        self.sub_agents = sub_agents or []
        self._agent = None
        
        logger.info(f"Initializing agent '{name}' with model '{self.model}'")
        
        if ADK_AVAILABLE and config.GOOGLE_API_KEY:
            try:
                self._init_real_agent()
            except Exception as e:
                logger.error(f"Failed to initialize real ADK agent: {e}")
                logger.warning("Falling back to mock mode")
                self._agent = None
        else:
            logger.info(f"Agent '{name}' running in mock mode")

    def _init_real_agent(self):
        """Initialize the real Google ADK agent using Agent."""
        # Create the agent with the real ADK API
        agent_kwargs = {
            "name": self.name,
            "model": self.model,
            "description": self.description,
        }
        
        if self.instruction:
            agent_kwargs["instruction"] = self.instruction
        
        if self.tools:
            agent_kwargs["tools"] = self.tools
        
        if self.sub_agents:
            agent_kwargs["sub_agents"] = self.sub_agents
        
        # Use Agent from google.adk
        self._agent = Agent(**agent_kwargs)
        logger.info(f"Real ADK agent '{self.name}' initialized successfully")

    def run(self, input_text: str, context: dict = None) -> str:
        """
        Run the agent with the given input.
        
        Args:
            input_text: The input prompt for the agent
            context: Optional context dictionary
            
        Returns:
            Agent's response as a string
        """
        logger.info(f"Agent '{self.name}' processing request")
        
        if self._agent and ADK_AVAILABLE and config.GOOGLE_API_KEY:
            try:
                # Use Google Generative AI directly instead of problematic ADK Runner
                import google.generativeai as genai
                
                # Configure API
                genai.configure(api_key=config.GOOGLE_API_KEY)
                
                # Create model
                model = genai.GenerativeModel(
                    model_name=self.model,
                    system_instruction=self.instruction if self.instruction else None
                )
                
                # Generate response
                logger.debug(f"Sending request to Gemini API: {self.model}")
                response = model.generate_content(input_text)
                response_text = response.text
                
                logger.info(f"Agent '{self.name}' completed successfully (Gemini API)")
                return response_text.strip()
            except Exception as e:
                logger.error(f"Error running agent '{self.name}' with Gemini API: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return f"Error: {str(e)}"
        else:
            # Mock response
            mock_response = f"[MOCK] Agent '{self.name}' received: {input_text}"
            if self.tools:
                mock_response += f" (with {len(self.tools)} tools)"
            if self.sub_agents:
                mock_response += f" (coordinating {len(self.sub_agents)} sub-agents)"
            logger.debug(f"Mock response generated for agent '{self.name}'")
            return mock_response



    def add_tool(self, tool: Any):
        """Add a tool to the agent."""
        self.tools.append(tool)
        logger.debug(f"Added tool to agent '{self.name}'")
        
        # If real agent exists, reinitialize with new tools
        if self._agent and ADK_AVAILABLE:
            try:
                self._init_real_agent()
            except Exception as e:
                logger.error(f"Failed to reinitialize agent with new tool: {e}")

    def add_sub_agent(self, sub_agent):
        """Add a sub-agent for multi-agent coordination."""
        self.sub_agents.append(sub_agent)
        logger.debug(f"Added sub-agent to agent '{self.name}'")
        
        # If real agent exists, reinitialize with new sub-agents
        if self._agent and ADK_AVAILABLE:
            try:
                self._init_real_agent()
            except Exception as e:
                logger.error(f"Failed to reinitialize agent with new sub-agent: {e}")


