"""
Agent Registry System for ADK Microservice.

This module provides a plugin-based architecture for managing agents:
- Auto-discovery of agents from the agents directory
- Dynamic registration and deregistration
- Agent lifecycle management
- Metadata and capability tracking
- Hot-reloading support (development mode)
"""
from typing import Dict, List, Any, Optional, Callable, Type, Set
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
from pathlib import Path
import importlib
import importlib.util
import inspect
import os
import threading
from datetime import datetime

from app.utils.logger import setup_logger
from app.config import config

logger = setup_logger(__name__)


class AgentStatus(Enum):
    """Agent lifecycle status."""
    REGISTERED = "registered"
    ACTIVE = "active"
    INACTIVE = "inactive"
    ERROR = "error"
    LOADING = "loading"


class AgentCapability(Enum):
    """Standard agent capabilities."""
    CHAT = "chat"
    REASONING = "reasoning"
    CODE_GENERATION = "code_generation"
    DATA_ANALYSIS = "data_analysis"
    WEB_SEARCH = "web_search"
    FILE_OPERATIONS = "file_operations"
    MULTI_AGENT = "multi_agent"
    MEMORY = "memory"
    TOOL_USE = "tool_use"
    CUSTOM = "custom"


@dataclass
class AgentMetadata:
    """Metadata for a registered agent."""
    name: str
    description: str
    version: str = "1.0.0"
    author: str = "unknown"
    capabilities: Set[AgentCapability] = field(default_factory=set)
    tags: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    config_schema: Optional[Dict[str, Any]] = None
    status: AgentStatus = AgentStatus.REGISTERED
    registered_at: datetime = field(default_factory=datetime.now)
    last_used: Optional[datetime] = None
    use_count: int = 0
    error_message: Optional[str] = None
    module_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "author": self.author,
            "capabilities": [c.value for c in self.capabilities],
            "tags": self.tags,
            "dependencies": self.dependencies,
            "status": self.status.value,
            "registered_at": self.registered_at.isoformat(),
            "last_used": self.last_used.isoformat() if self.last_used else None,
            "use_count": self.use_count,
            "module_path": self.module_path
        }


@dataclass
class AgentRegistration:
    """Complete agent registration including instance and metadata."""
    agent: Any  # The actual agent instance
    metadata: AgentMetadata
    factory: Optional[Callable] = None  # Optional factory function for creating new instances


class AgentRegistry:
    """
    Central registry for all agents in the system.
    
    Provides:
    - Agent registration and deregistration
    - Auto-discovery from agents directory
    - Capability-based lookup
    - Lifecycle management
    - Thread-safe operations
    """
    
    _instance: Optional["AgentRegistry"] = None
    _lock = threading.Lock()
    
    def __new__(cls) -> "AgentRegistry":
        """Singleton pattern for global registry access."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._agents: Dict[str, AgentRegistration] = {}
        self._capability_index: Dict[AgentCapability, Set[str]] = {
            cap: set() for cap in AgentCapability
        }
        self._tag_index: Dict[str, Set[str]] = {}
        self._hooks: Dict[str, List[Callable]] = {
            "pre_register": [],
            "post_register": [],
            "pre_deregister": [],
            "post_deregister": [],
            "on_error": []
        }
        self._initialized = True
        logger.info("AgentRegistry initialized")
    
    def register(
        self,
        agent: Any,
        name: Optional[str] = None,
        description: Optional[str] = None,
        capabilities: Optional[Set[AgentCapability]] = None,
        tags: Optional[List[str]] = None,
        version: str = "1.0.0",
        author: str = "unknown",
        factory: Optional[Callable] = None,
        metadata: Optional[AgentMetadata] = None
    ) -> bool:
        """
        Register an agent with the registry.
        
        Args:
            agent: The agent instance to register
            name: Agent name (defaults to agent.name if available)
            description: Agent description
            capabilities: Set of agent capabilities
            tags: List of tags for categorization
            version: Agent version string
            author: Agent author
            factory: Optional factory function for creating new instances
            metadata: Optional pre-built metadata object
            
        Returns:
            True if registration successful, False otherwise
        """
        try:
            # Determine agent name
            agent_name = name or getattr(agent, 'name', None)
            if not agent_name:
                raise ValueError("Agent must have a name")
            
            # Run pre-register hooks
            for hook in self._hooks["pre_register"]:
                hook(agent, agent_name)
            
            # Create or use provided metadata
            if metadata is None:
                metadata = AgentMetadata(
                    name=agent_name,
                    description=description or getattr(agent, 'description', f"Agent {agent_name}"),
                    version=version,
                    author=author,
                    capabilities=capabilities or self._detect_capabilities(agent),
                    tags=tags or [],
                    status=AgentStatus.ACTIVE
                )
            
            # Create registration
            registration = AgentRegistration(
                agent=agent,
                metadata=metadata,
                factory=factory
            )
            
            # Store in registry
            with self._lock:
                if agent_name in self._agents:
                    logger.warning(f"Overwriting existing agent: {agent_name}")
                
                self._agents[agent_name] = registration
                
                # Update capability index
                for cap in metadata.capabilities:
                    self._capability_index[cap].add(agent_name)
                
                # Update tag index
                for tag in metadata.tags:
                    if tag not in self._tag_index:
                        self._tag_index[tag] = set()
                    self._tag_index[tag].add(agent_name)
            
            # Run post-register hooks
            for hook in self._hooks["post_register"]:
                hook(agent, agent_name)
            
            logger.info(f"Registered agent: {agent_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to register agent: {e}")
            for hook in self._hooks["on_error"]:
                hook(agent, e)
            return False
    
    def deregister(self, name: str) -> bool:
        """
        Remove an agent from the registry.
        
        Args:
            name: Name of the agent to remove
            
        Returns:
            True if deregistration successful, False if agent not found
        """
        try:
            with self._lock:
                if name not in self._agents:
                    logger.warning(f"Agent not found: {name}")
                    return False
                
                registration = self._agents[name]
                
                # Run pre-deregister hooks
                for hook in self._hooks["pre_deregister"]:
                    hook(registration.agent, name)
                
                # Remove from indexes
                for cap in registration.metadata.capabilities:
                    self._capability_index[cap].discard(name)
                
                for tag in registration.metadata.tags:
                    if tag in self._tag_index:
                        self._tag_index[tag].discard(name)
                
                # Remove from registry
                del self._agents[name]
            
            # Run post-deregister hooks
            for hook in self._hooks["post_deregister"]:
                hook(name)
            
            logger.info(f"Deregistered agent: {name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to deregister agent {name}: {e}")
            return False
    
    def get(self, name: str) -> Optional[Any]:
        """
        Get an agent by name.
        
        Args:
            name: Agent name
            
        Returns:
            Agent instance or None if not found
        """
        registration = self._agents.get(name)
        if registration:
            registration.metadata.last_used = datetime.now()
            registration.metadata.use_count += 1
            return registration.agent
        return None
    
    def get_registration(self, name: str) -> Optional[AgentRegistration]:
        """Get the full registration for an agent."""
        return self._agents.get(name)
    
    def get_metadata(self, name: str) -> Optional[AgentMetadata]:
        """Get metadata for an agent."""
        registration = self._agents.get(name)
        return registration.metadata if registration else None
    
    def list_agents(self) -> List[str]:
        """List all registered agent names."""
        return list(self._agents.keys())
    
    def list_all(self) -> Dict[str, AgentMetadata]:
        """List all agents with their metadata."""
        return {name: reg.metadata for name, reg in self._agents.items()}
    
    def find_by_capability(self, capability: AgentCapability) -> List[str]:
        """Find agents with a specific capability."""
        return list(self._capability_index.get(capability, set()))
    
    def find_by_tag(self, tag: str) -> List[str]:
        """Find agents with a specific tag."""
        return list(self._tag_index.get(tag, set()))
    
    def find_by_capabilities(
        self, 
        capabilities: Set[AgentCapability],
        match_all: bool = True
    ) -> List[str]:
        """
        Find agents matching multiple capabilities.
        
        Args:
            capabilities: Set of required capabilities
            match_all: If True, agent must have all capabilities; if False, any
            
        Returns:
            List of matching agent names
        """
        if not capabilities:
            return self.list_agents()
        
        results = set()
        for cap in capabilities:
            agents_with_cap = self._capability_index.get(cap, set())
            if not results:
                results = agents_with_cap.copy()
            elif match_all:
                results &= agents_with_cap
            else:
                results |= agents_with_cap
        
        return list(results)
    
    def _detect_capabilities(self, agent: Any) -> Set[AgentCapability]:
        """Auto-detect agent capabilities based on its attributes."""
        capabilities = {AgentCapability.CHAT}  # All agents can chat
        
        # Check for tools
        tools = getattr(agent, 'tools', [])
        if tools:
            capabilities.add(AgentCapability.TOOL_USE)
            
            # Check tool types
            for tool in tools:
                tool_name = getattr(tool, '__name__', str(tool)).lower()
                if any(kw in tool_name for kw in ['search', 'web', 'google']):
                    capabilities.add(AgentCapability.WEB_SEARCH)
                if any(kw in tool_name for kw in ['file', 'read', 'write', 'directory']):
                    capabilities.add(AgentCapability.FILE_OPERATIONS)
                if any(kw in tool_name for kw in ['code', 'execute', 'python']):
                    capabilities.add(AgentCapability.CODE_GENERATION)
                if any(kw in tool_name for kw in ['data', 'analyze', 'csv', 'sql']):
                    capabilities.add(AgentCapability.DATA_ANALYSIS)
        
        # Check for sub-agents
        if getattr(agent, 'sub_agents', []):
            capabilities.add(AgentCapability.MULTI_AGENT)
        
        # Check for reasoning
        if hasattr(agent, 'thinking_engine') or hasattr(agent, 'reasoning_config'):
            capabilities.add(AgentCapability.REASONING)
        
        return capabilities
    
    def add_hook(self, event: str, callback: Callable) -> None:
        """Add a hook for registry events."""
        if event in self._hooks:
            self._hooks[event].append(callback)
    
    def remove_hook(self, event: str, callback: Callable) -> None:
        """Remove a hook."""
        if event in self._hooks and callback in self._hooks[event]:
            self._hooks[event].remove(callback)
    
    def clear(self) -> None:
        """Clear all registered agents."""
        with self._lock:
            self._agents.clear()
            for cap in AgentCapability:
                self._capability_index[cap].clear()
            self._tag_index.clear()
        logger.info("Registry cleared")
    
    def count(self) -> int:
        """Get the number of registered agents."""
        return len(self._agents)


class AgentLoader:
    """
    Utility class for loading agents from files and directories.
    
    Supports:
    - Loading from Python modules
    - Directory scanning with pattern matching
    - Hot reloading (development mode)
    """
    
    def __init__(
        self,
        registry: Optional[AgentRegistry] = None,
        agents_dir: Optional[str] = None
    ):
        self.registry = registry or AgentRegistry()
        self.agents_dir = agents_dir or os.path.join(
            os.path.dirname(os.path.dirname(__file__)), 
            "agents"
        )
        self._loaded_modules: Dict[str, Any] = {}
    
    def load_from_module(self, module_path: str) -> List[str]:
        """
        Load agents from a Python module.
        
        Args:
            module_path: Dotted module path (e.g., 'app.agents.my_agent')
            
        Returns:
            List of loaded agent names
        """
        loaded = []
        try:
            module = importlib.import_module(module_path)
            self._loaded_modules[module_path] = module
            
            # Look for 'agent' attribute (single agent pattern)
            if hasattr(module, 'agent'):
                agent = module.agent
                if self.registry.register(agent):
                    agent_name = getattr(agent, 'name', module_path.split('.')[-1])
                    loaded.append(agent_name)
                    # Update module path in metadata
                    metadata = self.registry.get_metadata(agent_name)
                    if metadata:
                        metadata.module_path = module_path
            
            # Look for 'agents' list (multi-agent pattern)
            if hasattr(module, 'agents'):
                for agent in module.agents:
                    if self.registry.register(agent):
                        agent_name = getattr(agent, 'name', 'unknown')
                        loaded.append(agent_name)
                        metadata = self.registry.get_metadata(agent_name)
                        if metadata:
                            metadata.module_path = module_path
            
            # Look for agent factory function
            if hasattr(module, 'create_agent'):
                # Store factory for lazy instantiation
                factory = module.create_agent
                if callable(factory):
                    agent = factory()
                    if self.registry.register(agent, factory=factory):
                        agent_name = getattr(agent, 'name', module_path.split('.')[-1])
                        loaded.append(agent_name)
            
            logger.info(f"Loaded {len(loaded)} agent(s) from {module_path}")
            return loaded
            
        except Exception as e:
            logger.error(f"Failed to load module {module_path}: {e}")
            return []
    
    def load_from_file(self, file_path: str) -> List[str]:
        """
        Load agents from a Python file.
        
        Args:
            file_path: Path to Python file
            
        Returns:
            List of loaded agent names
        """
        try:
            path = Path(file_path)
            if not path.exists() or not path.suffix == '.py':
                logger.warning(f"Invalid file: {file_path}")
                return []
            
            # Create module spec and load
            module_name = path.stem
            spec = importlib.util.spec_from_file_location(module_name, file_path)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self._loaded_modules[file_path] = module
                
                # Same logic as load_from_module
                loaded = []
                if hasattr(module, 'agent'):
                    agent = module.agent
                    if self.registry.register(agent):
                        agent_name = getattr(agent, 'name', module_name)
                        loaded.append(agent_name)
                        metadata = self.registry.get_metadata(agent_name)
                        if metadata:
                            metadata.module_path = file_path
                
                return loaded
            
            return []
            
        except Exception as e:
            logger.error(f"Failed to load file {file_path}: {e}")
            return []
    
    def load_directory(
        self,
        pattern: str = "*_agent.py",
        recursive: bool = False
    ) -> Dict[str, List[str]]:
        """
        Load all agents from a directory matching a pattern.
        
        Args:
            pattern: Glob pattern for matching files (default: *_agent.py)
            recursive: Whether to search subdirectories
            
        Returns:
            Dict mapping file paths to loaded agent names
        """
        results = {}
        agents_path = Path(self.agents_dir)
        
        if not agents_path.exists():
            logger.warning(f"Agents directory not found: {self.agents_dir}")
            return results
        
        # Find matching files
        if recursive:
            files = agents_path.rglob(pattern)
        else:
            files = agents_path.glob(pattern)
        
        for file_path in files:
            if file_path.name.startswith('_'):
                continue  # Skip __init__.py etc.
            
            # Build proper module path relative to app package
            # e.g., app/agents/code_assistant_agent.py -> app.agents.code_assistant_agent
            module_path = f"app.agents.{file_path.stem}"
            
            loaded = self.load_from_module(module_path)
            if loaded:
                results[str(file_path)] = loaded
        
        total = sum(len(v) for v in results.values())
        logger.info(f"Loaded {total} agent(s) from {len(results)} file(s)")
        return results
    
    def reload_module(self, module_path: str) -> List[str]:
        """
        Reload a module and update the registry.
        
        Useful for development mode hot-reloading.
        """
        if module_path in self._loaded_modules:
            # Deregister old agents
            old_module = self._loaded_modules[module_path]
            if hasattr(old_module, 'agent'):
                agent_name = getattr(old_module.agent, 'name', module_path.split('.')[-1])
                self.registry.deregister(agent_name)
            
            # Reload module
            importlib.reload(old_module)
        
        return self.load_from_module(module_path)
    
    def reload_all(self) -> Dict[str, List[str]]:
        """Reload all previously loaded modules."""
        results = {}
        for module_path in list(self._loaded_modules.keys()):
            loaded = self.reload_module(module_path)
            if loaded:
                results[module_path] = loaded
        return results


# Decorator for easy agent registration
def register_agent(
    name: Optional[str] = None,
    description: Optional[str] = None,
    capabilities: Optional[Set[AgentCapability]] = None,
    tags: Optional[List[str]] = None,
    version: str = "1.0.0",
    author: str = "unknown"
):
    """
    Decorator for registering an agent class or factory function.
    
    Usage:
        @register_agent(name="my_agent", capabilities={AgentCapability.CHAT})
        def create_my_agent():
            return ADKAgent(...)
            
        # Or with a class
        @register_agent(name="my_agent")
        class MyAgent(ADKAgent):
            ...
    """
    def decorator(obj):
        registry = AgentRegistry()
        
        if inspect.isclass(obj):
            # It's a class, instantiate it
            agent = obj()
            agent_name = name or getattr(agent, 'name', obj.__name__)
        elif callable(obj):
            # It's a factory function
            agent = obj()
            agent_name = name or getattr(agent, 'name', obj.__name__)
        else:
            raise ValueError("Decorator can only be applied to classes or functions")
        
        registry.register(
            agent=agent,
            name=agent_name,
            description=description,
            capabilities=capabilities,
            tags=tags,
            version=version,
            author=author,
            factory=obj if callable(obj) and not inspect.isclass(obj) else None
        )
        
        return obj
    
    return decorator


# Global registry instance
agent_registry = AgentRegistry()


# Convenience functions
def get_registry() -> AgentRegistry:
    """Get the global agent registry instance."""
    return agent_registry


def get_agent(name: str) -> Optional[Any]:
    """Get an agent from the global registry."""
    return agent_registry.get(name)


def list_agents() -> List[str]:
    """List all registered agents."""
    return agent_registry.list_agents()


def find_agents_by_capability(capability: AgentCapability) -> List[str]:
    """Find agents with a specific capability."""
    return agent_registry.find_by_capability(capability)
