"""
Base Agent Classes and Interfaces for ADK Microservice.

This module provides:
- Abstract base classes for consistent agent interfaces
- Mixins for adding capabilities to agents
- Builder pattern for flexible agent construction
- Type hints and protocols for type safety
"""
from typing import (
    List, Dict, Any, Optional, Callable, TypeVar, Generic,
    Protocol, runtime_checkable, Union
)
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import asyncio

from app.utils.logger import setup_logger
from app.config import config

logger = setup_logger(__name__)

T = TypeVar('T')


# =============================================================================
# Protocols (Structural Typing)
# =============================================================================

@runtime_checkable
class Runnable(Protocol):
    """Protocol for objects that can be run with input."""
    
    def run(self, input_text: str, context: Optional[Dict[str, Any]] = None) -> str:
        """Run the agent with input text."""
        ...


@runtime_checkable
class AsyncRunnable(Protocol):
    """Protocol for async runnable objects."""
    
    async def run_async(self, input_text: str, context: Optional[Dict[str, Any]] = None) -> str:
        """Run the agent asynchronously."""
        ...


@runtime_checkable
class ToolUser(Protocol):
    """Protocol for objects that use tools."""
    
    tools: List[Any]
    
    def add_tool(self, tool: Any) -> None:
        """Add a tool to the agent."""
        ...


@runtime_checkable
class MultiAgent(Protocol):
    """Protocol for multi-agent coordinators."""
    
    sub_agents: List[Any]
    
    def add_sub_agent(self, agent: Any) -> None:
        """Add a sub-agent."""
        ...


# =============================================================================
# Abstract Base Classes
# =============================================================================

class BaseAgent(ABC):
    """
    Abstract base class for all agents.
    
    Provides the core interface that all agents must implement.
    """
    
    def __init__(
        self,
        name: str,
        description: str = "",
        model: Optional[str] = None,
        instruction: Optional[str] = None
    ):
        self.name = name
        self.description = description or f"Agent {name}"
        self.model = model or config.DEFAULT_MODEL
        self.instruction = instruction
        self._metadata: Dict[str, Any] = {}
    
    @abstractmethod
    def run(self, input_text: str, context: Optional[Dict[str, Any]] = None) -> str:
        """
        Run the agent with the given input.
        
        Args:
            input_text: User input or query
            context: Optional context dictionary
            
        Returns:
            Agent's response as string
        """
        pass
    
    async def run_async(self, input_text: str, context: Optional[Dict[str, Any]] = None) -> str:
        """
        Async version of run. Default implementation wraps sync run.
        
        Override this for truly async implementations.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.run(input_text, context))
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get agent metadata."""
        return {
            "name": self.name,
            "description": self.description,
            "model": self.model,
            **self._metadata
        }
    
    def set_metadata(self, key: str, value: Any) -> None:
        """Set a metadata value."""
        self._metadata[key] = value
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"


class ToolAgent(BaseAgent):
    """
    Base class for agents that use tools.
    
    Extends BaseAgent with tool management capabilities.
    """
    
    def __init__(
        self,
        name: str,
        tools: Optional[List[Any]] = None,
        **kwargs
    ):
        super().__init__(name, **kwargs)
        self.tools: List[Any] = tools or []
    
    def add_tool(self, tool: Any) -> "ToolAgent":
        """Add a tool to the agent. Returns self for chaining."""
        if tool not in self.tools:
            self.tools.append(tool)
            logger.debug(f"Added tool to agent '{self.name}'")
        return self
    
    def remove_tool(self, tool: Any) -> bool:
        """Remove a tool from the agent."""
        if tool in self.tools:
            self.tools.remove(tool)
            return True
        return False
    
    def get_tool_names(self) -> List[str]:
        """Get names of all tools."""
        return [
            getattr(t, '__name__', getattr(t, 'name', str(t)))
            for t in self.tools
        ]
    
    def get_metadata(self) -> Dict[str, Any]:
        metadata = super().get_metadata()
        metadata["tools"] = self.get_tool_names()
        metadata["tools_count"] = len(self.tools)
        return metadata


class CoordinatorAgent(ToolAgent):
    """
    Base class for multi-agent coordinators.
    
    Manages a hierarchy of sub-agents for complex task delegation.
    """
    
    def __init__(
        self,
        name: str,
        sub_agents: Optional[List[Any]] = None,
        **kwargs
    ):
        super().__init__(name, **kwargs)
        self.sub_agents: List[Any] = sub_agents or []
    
    def add_sub_agent(self, agent: Any) -> "CoordinatorAgent":
        """Add a sub-agent. Returns self for chaining."""
        if agent not in self.sub_agents:
            self.sub_agents.append(agent)
            logger.debug(f"Added sub-agent to coordinator '{self.name}'")
        return self
    
    def remove_sub_agent(self, agent: Any) -> bool:
        """Remove a sub-agent."""
        if agent in self.sub_agents:
            self.sub_agents.remove(agent)
            return True
        return False
    
    def get_sub_agent(self, name: str) -> Optional[Any]:
        """Get a sub-agent by name."""
        for agent in self.sub_agents:
            if getattr(agent, 'name', None) == name:
                return agent
        return None
    
    def get_sub_agent_names(self) -> List[str]:
        """Get names of all sub-agents."""
        return [
            getattr(a, 'name', str(a))
            for a in self.sub_agents
        ]
    
    def get_metadata(self) -> Dict[str, Any]:
        metadata = super().get_metadata()
        metadata["sub_agents"] = self.get_sub_agent_names()
        metadata["sub_agents_count"] = len(self.sub_agents)
        return metadata


# =============================================================================
# Mixins for Adding Capabilities
# =============================================================================

class ReasoningMixin:
    """
    Mixin that adds reasoning capabilities to an agent.
    
    Usage:
        class MyAgent(ADKAgent, ReasoningMixin):
            pass
    """
    
    _thinking_engine = None
    _reasoning_config = None
    
    def enable_reasoning(
        self,
        strategy: str = "chain_of_thought",
        auto_select: bool = True,
        **kwargs
    ) -> "ReasoningMixin":
        """Enable reasoning capabilities."""
        from app.core.reasoning import ThinkingEngine, ReasoningStrategy
        
        self._reasoning_config = {
            "strategy": strategy,
            "auto_select": auto_select,
            **kwargs
        }
        
        self._thinking_engine = ThinkingEngine(
            default_strategy=ReasoningStrategy(strategy),
            enable_auto_select=auto_select,
            **kwargs
        )
        
        logger.info(f"Enabled reasoning for agent with strategy: {strategy}")
        return self
    
    def get_reasoning_prompt(self, query: str) -> str:
        """Get a reasoning-enhanced prompt for the query."""
        if self._thinking_engine:
            return self._thinking_engine.get_reasoning_prompt(query)
        return query
    
    def wrap_instruction_with_reasoning(self, instruction: str) -> str:
        """Wrap an instruction with reasoning guidelines."""
        if self._thinking_engine:
            return self._thinking_engine.wrap_instruction_with_reasoning(instruction)
        return instruction
    
    @property
    def has_reasoning(self) -> bool:
        """Check if reasoning is enabled."""
        return self._thinking_engine is not None


class MemoryMixin:
    """
    Mixin that adds memory capabilities to an agent.
    """
    
    _memory_manager = None
    _session_id = None
    
    def enable_memory(self, session_id: str) -> "MemoryMixin":
        """Enable memory for the given session."""
        try:
            from app.memory.manager import MemoryManager
            self._session_id = session_id
            self._memory_manager = MemoryManager(session_id)
            logger.info(f"Enabled memory for session: {session_id}")
        except ImportError:
            logger.warning("Memory module not available")
        return self
    
    async def get_memory_context(self, query: str, tools: List[Any] = None) -> str:
        """Get memory context for a query."""
        if self._memory_manager:
            return await self._memory_manager.get_full_context(query, tools)
        return ""
    
    async def save_to_memory(self, user_input: str, response: str) -> None:
        """Save an interaction to memory."""
        if self._memory_manager:
            await self._memory_manager.add_interaction(user_input, response)
    
    @property
    def has_memory(self) -> bool:
        """Check if memory is enabled."""
        return self._memory_manager is not None


class StreamingMixin:
    """
    Mixin that adds streaming response capabilities.
    """
    
    _streaming_enabled = False
    _stream_callback: Optional[Callable[[str], None]] = None
    
    def enable_streaming(
        self,
        callback: Optional[Callable[[str], None]] = None
    ) -> "StreamingMixin":
        """Enable streaming responses."""
        self._streaming_enabled = True
        self._stream_callback = callback
        return self
    
    def disable_streaming(self) -> "StreamingMixin":
        """Disable streaming responses."""
        self._streaming_enabled = False
        self._stream_callback = None
        return self
    
    async def stream(self, input_text: str, context: Dict[str, Any] = None):
        """Stream response chunks. Override in implementation."""
        # Default implementation just yields the full response
        response = await self.run_async(input_text, context)
        yield response
    
    @property
    def is_streaming(self) -> bool:
        """Check if streaming is enabled."""
        return self._streaming_enabled


# =============================================================================
# Agent Builder Pattern
# =============================================================================

class AgentBuilder(Generic[T]):
    """
    Builder pattern for creating agents with fluent interface.
    
    Usage:
        agent = (AgentBuilder(ADKAgent)
            .name("my_agent")
            .description("A helpful agent")
            .instruction("You are a helpful assistant")
            .add_tool(my_tool)
            .with_reasoning("chain_of_thought")
            .build())
    """
    
    def __init__(self, agent_class: type):
        self._agent_class = agent_class
        self._config: Dict[str, Any] = {}
        self._tools: List[Any] = []
        self._sub_agents: List[Any] = []
        self._reasoning_config: Optional[Dict[str, Any]] = None
        self._memory_session: Optional[str] = None
        self._post_build_hooks: List[Callable] = []
    
    def name(self, name: str) -> "AgentBuilder[T]":
        """Set agent name."""
        self._config["name"] = name
        return self
    
    def description(self, description: str) -> "AgentBuilder[T]":
        """Set agent description."""
        self._config["description"] = description
        return self
    
    def instruction(self, instruction: str) -> "AgentBuilder[T]":
        """Set agent instruction."""
        self._config["instruction"] = instruction
        return self
    
    def model(self, model: str) -> "AgentBuilder[T]":
        """Set the model to use."""
        self._config["model"] = model
        return self
    
    def add_tool(self, tool: Any) -> "AgentBuilder[T]":
        """Add a tool to the agent."""
        self._tools.append(tool)
        return self
    
    def add_tools(self, tools: List[Any]) -> "AgentBuilder[T]":
        """Add multiple tools."""
        self._tools.extend(tools)
        return self
    
    def add_sub_agent(self, agent: Any) -> "AgentBuilder[T]":
        """Add a sub-agent."""
        self._sub_agents.append(agent)
        return self
    
    def add_sub_agents(self, agents: List[Any]) -> "AgentBuilder[T]":
        """Add multiple sub-agents."""
        self._sub_agents.extend(agents)
        return self
    
    def with_reasoning(
        self,
        strategy: str = "chain_of_thought",
        auto_select: bool = True,
        **kwargs
    ) -> "AgentBuilder[T]":
        """Enable reasoning with specified strategy."""
        self._reasoning_config = {
            "strategy": strategy,
            "auto_select": auto_select,
            **kwargs
        }
        return self
    
    def with_memory(self, session_id: str) -> "AgentBuilder[T]":
        """Enable memory for a session."""
        self._memory_session = session_id
        return self
    
    def with_config(self, **kwargs) -> "AgentBuilder[T]":
        """Add arbitrary configuration."""
        self._config.update(kwargs)
        return self
    
    def on_build(self, hook: Callable[[T], None]) -> "AgentBuilder[T]":
        """Add a post-build hook."""
        self._post_build_hooks.append(hook)
        return self
    
    def build(self) -> T:
        """Build and return the configured agent."""
        # Prepare constructor args
        if self._tools:
            self._config["tools"] = self._tools
        if self._sub_agents:
            self._config["sub_agents"] = self._sub_agents
        
        # Create agent
        agent = self._agent_class(**self._config)
        
        # Apply reasoning if configured
        if self._reasoning_config and hasattr(agent, 'enable_reasoning'):
            agent.enable_reasoning(**self._reasoning_config)
        
        # Apply memory if configured
        if self._memory_session and hasattr(agent, 'enable_memory'):
            agent.enable_memory(self._memory_session)
        
        # Run post-build hooks
        for hook in self._post_build_hooks:
            hook(agent)
        
        logger.info(f"Built agent: {agent.name}")
        return agent


# =============================================================================
# Agent Factory
# =============================================================================

class AgentFactory:
    """
    Factory for creating common agent configurations.
    
    Provides pre-configured agent templates.
    """
    
    _templates: Dict[str, Dict[str, Any]] = {}
    
    @classmethod
    def register_template(cls, name: str, config: Dict[str, Any]) -> None:
        """Register an agent template."""
        cls._templates[name] = config
        logger.debug(f"Registered agent template: {name}")
    
    @classmethod
    def create(
        cls,
        template: str,
        agent_class: type,
        overrides: Optional[Dict[str, Any]] = None
    ) -> Any:
        """Create an agent from a template."""
        if template not in cls._templates:
            raise ValueError(f"Unknown template: {template}")
        
        config = cls._templates[template].copy()
        if overrides:
            config.update(overrides)
        
        return agent_class(**config)
    
    @classmethod
    def list_templates(cls) -> List[str]:
        """List available templates."""
        return list(cls._templates.keys())


# Register default templates
AgentFactory.register_template("chat", {
    "name": "chat_agent",
    "description": "A general-purpose chat agent",
    "instruction": "You are a helpful assistant. Respond clearly and concisely."
})

AgentFactory.register_template("code_assistant", {
    "name": "code_assistant",
    "description": "A programming assistant",
    "instruction": """You are an expert programming assistant. You can help with:
- Writing and reviewing code
- Debugging issues
- Explaining code concepts
- Suggesting improvements

Always provide clear, well-documented code with explanations."""
})

AgentFactory.register_template("researcher", {
    "name": "researcher",
    "description": "A research assistant",
    "instruction": """You are an expert research assistant. You can help with:
- Finding and synthesizing information
- Conducting thorough research on topics
- Providing well-sourced answers
- Analyzing and comparing information"""
})

AgentFactory.register_template("reasoning", {
    "name": "reasoning_agent",
    "description": "An agent with advanced reasoning capabilities",
    "instruction": """You are a careful, methodical thinker. When answering:
1. Break down complex problems step by step
2. Show your reasoning process clearly
3. Consider multiple perspectives
4. Verify your conclusions

Use structured thinking: <thinking>...</thinking> for internal reasoning."""
})
