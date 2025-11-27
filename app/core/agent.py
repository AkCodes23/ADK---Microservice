from typing import List, Callable, Any, Optional, Dict, Union
from app.config import config
from app.utils.logger import setup_logger
from app.core.base import (
    BaseAgent, ToolAgent, CoordinatorAgent,
    ReasoningMixin, MemoryMixin, StreamingMixin,
    AgentBuilder
)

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

# Import reasoning module
try:
    from app.core.reasoning import (
        ThinkingEngine, ReasoningStrategy, ReasoningConfig, ReasoningTrace
    )
    REASONING_AVAILABLE = True
except ImportError:
    REASONING_AVAILABLE = False
    logger.warning("Reasoning module not available")


class ADKAgent(ReasoningMixin, MemoryMixin, StreamingMixin):
    """
    A wrapper class for Google ADK Agents to standardize their interface.
    Supports both real ADK (using LlmAgent/Agent) and mock mode for development/testing.
    
    Features:
    - Automatic ADK integration when available
    - Mock mode for development/testing
    - Reasoning capabilities via ThinkingEngine
    - Memory integration (short-term, long-term, procedural)
    - Streaming support
    - Multi-agent coordination via sub_agents
    """
    def __init__(
        self, 
        name: str, 
        model: str = None,
        instruction: Optional[str] = None,
        description: Optional[str] = None,
        tools: List[Any] = None,
        sub_agents: List[Any] = None,
        # Reasoning configuration
        enable_reasoning: bool = False,
        reasoning_strategy: str = "chain_of_thought",
        reasoning_auto_select: bool = True,
        # Additional options
        auto_register: bool = False,
        tags: List[str] = None,
        version: str = "1.0.0"
    ):
        self.name = name
        self.model = model or config.DEFAULT_MODEL
        self.instruction = instruction
        self.description = description or f"Agent {name}"
        self.tools = tools or []
        self.sub_agents = sub_agents or []
        self._agent = None
        self._tags = tags or []
        self._version = version
        
        # Initialize reasoning if enabled
        self._thinking_engine = None
        self._reasoning_config = None
        if enable_reasoning and REASONING_AVAILABLE:
            self.enable_reasoning(
                strategy=reasoning_strategy,
                auto_select=reasoning_auto_select
            )
        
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
            # Extract the underlying ADK agents from ADKAgent wrappers
            real_sub_agents = []
            for sub_agent in self.sub_agents:
                if isinstance(sub_agent, ADKAgent) and sub_agent._agent is not None:
                    real_sub_agents.append(sub_agent._agent)
                elif hasattr(sub_agent, '_agent') and sub_agent._agent is not None:
                    real_sub_agents.append(sub_agent._agent)
                else:
                    logger.warning(f"Sub-agent has no initialized ADK agent, skipping")
            if real_sub_agents:
                agent_kwargs["sub_agents"] = real_sub_agents
        
        # Use Agent from google.adk
        self._agent = Agent(**agent_kwargs)
        logger.info(f"Real ADK agent '{self.name}' initialized successfully")

    def run(self, input_text: str, context: dict = None) -> str:
        """
        Run the agent with the given input.
        
        Args:
            input_text: The input prompt for the agent
            context: Optional context dictionary (can include 'session_id')
            
        Returns:
            Agent's response as a string
        """
        logger.info(f"Agent '{self.name}' processing request")
        
        # Apply reasoning enhancement if enabled
        enhanced_input = input_text
        reasoning_trace = None
        if self._thinking_engine and REASONING_AVAILABLE:
            # Get reasoning-enhanced prompt
            enhanced_input = self._thinking_engine.get_reasoning_prompt(input_text)
            logger.debug(f"Applied reasoning enhancement using {self._reasoning_config}")
        
        # Initialize memory manager if session_id is provided
        session_id = context.get('session_id') if context else None
        memory_manager = None
        
        if session_id:
            try:
                from app.memory.manager import MemoryManager
                memory_manager = MemoryManager(session_id)
                logger.debug(f"Memory manager initialized for session {session_id}")
            except Exception as e:
                logger.error(f"Failed to initialize memory manager: {e}")

        if self._agent and ADK_AVAILABLE and config.GOOGLE_API_KEY:
            try:
                # Use Google Generative AI directly instead of problematic ADK Runner
                import google.generativeai as genai
                import asyncio
                
                # Configure API
                genai.configure(api_key=config.GOOGLE_API_KEY)
                
                # Prepare system instruction with memory context
                system_instruction = self.instruction or ""
                
                # Wrap with reasoning guidelines if enabled
                if self._thinking_engine and REASONING_AVAILABLE:
                    system_instruction = self._thinking_engine.wrap_instruction_with_reasoning(
                        system_instruction
                    )
                
                if memory_manager:
                    # Retrieve context asynchronously
                    # Since run is synchronous, we need to run async memory methods
                    try:
                        loop = asyncio.get_event_loop()
                    except RuntimeError:
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        
                    # Pass tools to get procedural memory
                    memory_context = loop.run_until_complete(
                        memory_manager.get_full_context(input_text, self.tools)
                    )
                    
                    if memory_context:
                        system_instruction += f"\n\n{memory_context}"
                        logger.info(f"Injected memory context for session {session_id}")

                # Create model
                model = genai.GenerativeModel(
                    model_name=self.model,
                    system_instruction=system_instruction if system_instruction else None
                )
                
                # Generate response
                logger.debug(f"Sending request to Gemini API: {self.model}")
                response = model.generate_content(enhanced_input)
                response_text = response.text
                
                # Save interaction to memory
                if memory_manager:
                    loop.run_until_complete(
                        memory_manager.add_interaction(input_text, response_text)
                    )
                    logger.debug("Saved interaction to memory")
                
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

    def get_metadata(self) -> Dict[str, Any]:
        """Get agent metadata including tools and capabilities."""
        metadata = {
            "name": self.name,
            "description": self.description,
            "model": self.model,
            "version": self._version,
            "tags": self._tags,
            "tools": [getattr(t, '__name__', str(t)) for t in self.tools],
            "tools_count": len(self.tools),
            "sub_agents": [getattr(a, 'name', str(a)) for a in self.sub_agents],
            "sub_agents_count": len(self.sub_agents),
            "has_reasoning": self._thinking_engine is not None,
            "reasoning_strategy": self._reasoning_config.get("strategy") if self._reasoning_config else None,
            "is_real_adk": self._agent is not None
        }
        return metadata

    def think(self, query: str, strategy: str = None) -> Optional[ReasoningTrace]:
        """
        Perform structured thinking/reasoning on a query.
        
        Args:
            query: The query to reason about
            strategy: Optional specific reasoning strategy
            
        Returns:
            ReasoningTrace if reasoning is enabled, None otherwise
        """
        if not self._thinking_engine or not REASONING_AVAILABLE:
            logger.warning(f"Reasoning not enabled for agent '{self.name}'")
            return None
        
        import asyncio
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        strategy_enum = None
        if strategy:
            strategy_enum = ReasoningStrategy(strategy)
        
        return loop.run_until_complete(
            self._thinking_engine.think(query, strategy=strategy_enum)
        )

    def get_reasoning_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent reasoning history."""
        if self._thinking_engine:
            return self._thinking_engine.get_history(limit)
        return []

    def clone(self, new_name: str = None, **overrides) -> "ADKAgent":
        """
        Create a clone of this agent with optional overrides.
        
        Args:
            new_name: New name for the cloned agent
            **overrides: Any attributes to override
            
        Returns:
            New ADKAgent instance
        """
        clone_config = {
            "name": new_name or f"{self.name}_clone",
            "model": self.model,
            "instruction": self.instruction,
            "description": self.description,
            "tools": self.tools.copy(),
            "sub_agents": self.sub_agents.copy(),
            "enable_reasoning": self._thinking_engine is not None,
            "reasoning_strategy": self._reasoning_config.get("strategy") if self._reasoning_config else "chain_of_thought",
            "tags": self._tags.copy(),
            "version": self._version
        }
        clone_config.update(overrides)
        return ADKAgent(**clone_config)

    def __repr__(self) -> str:
        reasoning_str = f", reasoning={self._reasoning_config.get('strategy')}" if self._reasoning_config else ""
        return f"ADKAgent(name='{self.name}', model='{self.model}', tools={len(self.tools)}{reasoning_str})"


# =============================================================================
# Builder for ADKAgent
# =============================================================================

def agent_builder(name: str = None) -> AgentBuilder:
    """
    Create an AgentBuilder for ADKAgent.
    
    Usage:
        agent = (agent_builder("my_agent")
            .description("A helpful agent")
            .instruction("You are helpful")
            .with_reasoning("chain_of_thought")
            .add_tool(my_tool)
            .build())
    """
    builder = AgentBuilder(ADKAgent)
    if name:
        builder.name(name)
    return builder


# =============================================================================
# Quick creation functions
# =============================================================================

def create_reasoning_agent(
    name: str,
    instruction: str,
    strategy: str = "chain_of_thought",
    model: str = None,
    tools: List[Any] = None,
    **kwargs
) -> ADKAgent:
    """
    Quick function to create an agent with reasoning enabled.
    
    Args:
        name: Agent name
        instruction: Agent instruction
        strategy: Reasoning strategy
        model: Model to use
        tools: List of tools
        **kwargs: Additional agent configuration
        
    Returns:
        Configured ADKAgent with reasoning
    """
    return ADKAgent(
        name=name,
        instruction=instruction,
        model=model,
        tools=tools,
        enable_reasoning=True,
        reasoning_strategy=strategy,
        **kwargs
    )


def create_coordinator_agent(
    name: str,
    sub_agents: List[ADKAgent],
    instruction: str = None,
    model: str = None,
    **kwargs
) -> ADKAgent:
    """
    Quick function to create a multi-agent coordinator.
    
    Args:
        name: Coordinator name
        sub_agents: List of sub-agents to coordinate
        instruction: Coordinator instruction
        model: Model to use
        **kwargs: Additional configuration
        
    Returns:
        Configured coordinator ADKAgent
    """
    default_instruction = f"""You are a coordinator agent managing {len(sub_agents)} specialized agents.
Delegate tasks to the appropriate agent based on the user's needs.
Available agents: {', '.join(a.name for a in sub_agents)}"""
    
    return ADKAgent(
        name=name,
        instruction=instruction or default_instruction,
        model=model,
        sub_agents=sub_agents,
        **kwargs
    )
