"""
Core Module Exports.

This module provides easy access to core ADK functionality:
- ADKAgent: Main agent class with reasoning and memory support
- ThinkingEngine: Reasoning and structured thinking capabilities
- AgentRegistry: Plugin-based agent management
- Base classes and mixins for extending functionality
- Feature flags for controlled rollouts
- Event-driven architecture components
- Caching and performance utilities
"""

# Main agent class
from app.core.agent import (
    ADKAgent,
    ADK_AVAILABLE,
    agent_builder,
    create_reasoning_agent,
    create_coordinator_agent,
)

# Reasoning module
from app.core.reasoning import (
    ThinkingEngine,
    ReasoningStrategy,
    ReasoningTrace,
    ThoughtStep,
    ReasoningConfig,
    ReasoningModule,
    ChainOfThoughtReasoning,
    TreeOfThoughtReasoning,
    SelfReflectionReasoning,
    DecompositionReasoning,
    AnalogicalReasoning,
    create_thinking_engine,
)

# Registry and plugin system
from app.core.registry import (
    AgentRegistry,
    AgentLoader,
    AgentCapability,
    AgentStatus,
    AgentMetadata,
    AgentRegistration,
    agent_registry,
    register_agent,
    get_agent,
    list_agents,
    find_agents_by_capability,
)

# Base classes and mixins
from app.core.base import (
    BaseAgent,
    ToolAgent,
    CoordinatorAgent,
    ReasoningMixin,
    MemoryMixin,
    StreamingMixin,
    AgentBuilder,
    AgentFactory,
    Runnable,
    AsyncRunnable,
    ToolUser,
    MultiAgent,
)

# Feature flags
from app.core.feature_flags import (
    FeatureFlagManager,
    FeatureFlag,
    FlagType,
    FlagContext,
    get_feature_flags,
    feature_flag,
)

# Events
from app.core.events import (
    EventBus,
    Event,
    EventPriority,
    get_event_bus,
)

# Circuit breaker
from app.core.circuit_breaker import (
    CircuitBreaker,
    CircuitState,
)

# Caching
from app.core.cache import (
    ResponseCache,
    CacheConfig,
)

__all__ = [
    # Agent
    "ADKAgent",
    "ADK_AVAILABLE",
    "agent_builder",
    "create_reasoning_agent",
    "create_coordinator_agent",
    
    # Reasoning
    "ThinkingEngine",
    "ReasoningStrategy",
    "ReasoningTrace",
    "ThoughtStep",
    "ReasoningConfig",
    "ReasoningModule",
    "ChainOfThoughtReasoning",
    "TreeOfThoughtReasoning",
    "SelfReflectionReasoning",
    "DecompositionReasoning",
    "AnalogicalReasoning",
    "create_thinking_engine",
    
    # Registry
    "AgentRegistry",
    "AgentLoader",
    "AgentCapability",
    "AgentStatus",
    "AgentMetadata",
    "AgentRegistration",
    "agent_registry",
    "register_agent",
    "get_agent",
    "list_agents",
    "find_agents_by_capability",
    
    # Base classes
    "BaseAgent",
    "ToolAgent",
    "CoordinatorAgent",
    "ReasoningMixin",
    "MemoryMixin",
    "StreamingMixin",
    "AgentBuilder",
    "AgentFactory",
    "Runnable",
    "AsyncRunnable",
    "ToolUser",
    "MultiAgent",
    
    # Feature Flags
    "FeatureFlagManager",
    "FeatureFlag",
    "FlagType",
    "FlagContext",
    "get_feature_flags",
    "feature_flag",
    
    # Events
    "EventBus",
    "Event",
    "EventPriority",
    "get_event_bus",
    
    # Circuit Breaker
    "CircuitBreaker",
    "CircuitState",
    
    # Caching
    "ResponseCache",
    "CacheConfig",
]
