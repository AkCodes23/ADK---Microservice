"""
Lazy Agent Loading System.

This module provides lazy loading of agents to reduce memory usage
and startup time. Agents are loaded on-demand when first accessed.
"""
from typing import Dict, Any, Optional, Callable, Set, Type
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import importlib
import threading
import time
from datetime import datetime

from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class LoadState(Enum):
    """Agent loading state."""
    NOT_LOADED = "not_loaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"
    UNLOADED = "unloaded"


@dataclass
class AgentDescriptor:
    """
    Descriptor for a lazy-loaded agent.
    Contains metadata needed to load the agent on demand.
    """
    name: str
    module_path: str
    class_name: Optional[str] = None
    factory_name: str = "agent"  # Default export name
    state: LoadState = LoadState.NOT_LOADED
    instance: Optional[Any] = None
    error: Optional[str] = None
    load_time_ms: Optional[float] = None
    last_accessed: Optional[datetime] = None
    access_count: int = 0
    dependencies: Set[str] = field(default_factory=set)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "module_path": self.module_path,
            "state": self.state.value,
            "load_time_ms": self.load_time_ms,
            "last_accessed": self.last_accessed.isoformat() if self.last_accessed else None,
            "access_count": self.access_count,
            "error": self.error
        }


class LazyAgentLoader:
    """
    Lazy loader for agents.
    
    Agents are discovered at startup but only loaded when first accessed.
    Supports:
    - On-demand loading
    - Automatic unloading of idle agents
    - Preloading of frequently used agents
    - Dependency resolution
    """
    
    def __init__(
        self,
        auto_unload: bool = False,
        idle_timeout_seconds: int = 300,
        max_loaded_agents: int = 50
    ):
        self._descriptors: Dict[str, AgentDescriptor] = {}
        self._lock = threading.RLock()
        self._auto_unload = auto_unload
        self._idle_timeout = idle_timeout_seconds
        self._max_loaded = max_loaded_agents
        self._preload_list: Set[str] = set()
        
        logger.info(
            f"LazyAgentLoader initialized (auto_unload={auto_unload}, "
            f"idle_timeout={idle_timeout_seconds}s, max_loaded={max_loaded_agents})"
        )
    
    def discover(self, agents_dir: Path, pattern: str = "*_agent.py") -> int:
        """
        Discover agents in a directory without loading them.
        
        Args:
            agents_dir: Path to the agents directory
            pattern: Glob pattern for agent files
            
        Returns:
            Number of agents discovered
        """
        discovered = 0
        
        for file_path in agents_dir.glob(pattern):
            if file_path.name.startswith("_"):
                continue
            
            module_name = file_path.stem
            agent_name = module_name.replace("_agent", "")
            module_path = f"app.agents.{module_name}"
            
            descriptor = AgentDescriptor(
                name=agent_name,
                module_path=module_path
            )
            
            self._descriptors[agent_name] = descriptor
            discovered += 1
            logger.debug(f"Discovered agent: {agent_name} ({module_path})")
        
        logger.info(f"Discovered {discovered} agents (not loaded yet)")
        return discovered
    
    def register_descriptor(self, descriptor: AgentDescriptor) -> None:
        """Register an agent descriptor for lazy loading."""
        with self._lock:
            self._descriptors[descriptor.name] = descriptor
            logger.debug(f"Registered descriptor: {descriptor.name}")
    
    def get(self, name: str, load: bool = True) -> Optional[Any]:
        """
        Get an agent by name, loading it if necessary.
        
        Args:
            name: Agent name
            load: Whether to load the agent if not loaded
            
        Returns:
            Agent instance or None if not found
        """
        with self._lock:
            descriptor = self._descriptors.get(name)
            if not descriptor:
                return None
            
            # Update access tracking
            descriptor.last_accessed = datetime.now()
            descriptor.access_count += 1
            
            # Return if already loaded
            if descriptor.state == LoadState.LOADED and descriptor.instance:
                return descriptor.instance
            
            # Load if requested
            if load and descriptor.state != LoadState.LOADING:
                return self._load_agent(descriptor)
            
            return None
    
    def _load_agent(self, descriptor: AgentDescriptor) -> Optional[Any]:
        """Internal method to load an agent."""
        descriptor.state = LoadState.LOADING
        start_time = time.time()
        
        try:
            # Check if we need to unload agents first
            self._enforce_limits()
            
            # Import the module
            module = importlib.import_module(descriptor.module_path)
            
            # Get the agent instance
            if hasattr(module, descriptor.factory_name):
                agent = getattr(module, descriptor.factory_name)
            elif descriptor.class_name and hasattr(module, descriptor.class_name):
                agent_class = getattr(module, descriptor.class_name)
                agent = agent_class()
            else:
                raise AttributeError(
                    f"Module {descriptor.module_path} has no '{descriptor.factory_name}' "
                    f"or '{descriptor.class_name}' attribute"
                )
            
            # Store the instance
            descriptor.instance = agent
            descriptor.state = LoadState.LOADED
            descriptor.load_time_ms = (time.time() - start_time) * 1000
            descriptor.error = None
            
            logger.info(
                f"Loaded agent '{descriptor.name}' in {descriptor.load_time_ms:.2f}ms"
            )
            
            return agent
            
        except Exception as e:
            descriptor.state = LoadState.ERROR
            descriptor.error = str(e)
            descriptor.load_time_ms = (time.time() - start_time) * 1000
            logger.error(f"Failed to load agent '{descriptor.name}': {e}")
            return None
    
    def _enforce_limits(self) -> None:
        """Enforce maximum loaded agents limit by unloading idle agents."""
        loaded_count = sum(
            1 for d in self._descriptors.values() 
            if d.state == LoadState.LOADED
        )
        
        if loaded_count >= self._max_loaded:
            # Find and unload least recently used agents
            loaded = [
                d for d in self._descriptors.values()
                if d.state == LoadState.LOADED and d.name not in self._preload_list
            ]
            loaded.sort(key=lambda d: d.last_accessed or datetime.min)
            
            # Unload oldest agents
            to_unload = loaded_count - self._max_loaded + 1
            for descriptor in loaded[:to_unload]:
                self.unload(descriptor.name)
    
    def unload(self, name: str) -> bool:
        """
        Unload an agent to free memory.
        
        Args:
            name: Agent name
            
        Returns:
            True if unloaded, False if not found or not loaded
        """
        with self._lock:
            descriptor = self._descriptors.get(name)
            if not descriptor or descriptor.state != LoadState.LOADED:
                return False
            
            descriptor.instance = None
            descriptor.state = LoadState.UNLOADED
            logger.info(f"Unloaded agent: {name}")
            return True
    
    def preload(self, names: Set[str]) -> int:
        """
        Preload a set of agents at startup.
        
        Args:
            names: Set of agent names to preload
            
        Returns:
            Number of agents successfully preloaded
        """
        self._preload_list = names
        loaded = 0
        
        for name in names:
            if self.get(name, load=True):
                loaded += 1
        
        logger.info(f"Preloaded {loaded}/{len(names)} agents")
        return loaded
    
    def list_agents(self) -> Dict[str, Dict[str, Any]]:
        """List all discovered agents with their status."""
        return {
            name: descriptor.to_dict()
            for name, descriptor in self._descriptors.items()
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get loader statistics."""
        states = {}
        for state in LoadState:
            states[state.value] = sum(
                1 for d in self._descriptors.values() if d.state == state
            )
        
        total_load_time = sum(
            d.load_time_ms or 0 for d in self._descriptors.values()
        )
        
        total_accesses = sum(d.access_count for d in self._descriptors.values())
        
        return {
            "total_discovered": len(self._descriptors),
            "states": states,
            "total_load_time_ms": total_load_time,
            "total_accesses": total_accesses,
            "preloaded": list(self._preload_list),
            "max_loaded": self._max_loaded,
            "auto_unload": self._auto_unload
        }
    
    def reload(self, name: str) -> bool:
        """
        Reload an agent (unload then load).
        
        Args:
            name: Agent name
            
        Returns:
            True if reloaded successfully
        """
        with self._lock:
            descriptor = self._descriptors.get(name)
            if not descriptor:
                return False
            
            # Unload first
            if descriptor.state == LoadState.LOADED:
                self.unload(name)
            
            # Reimport the module to get fresh code
            try:
                module = importlib.import_module(descriptor.module_path)
                importlib.reload(module)
            except Exception as e:
                logger.error(f"Failed to reload module {descriptor.module_path}: {e}")
            
            # Load again
            return self.get(name, load=True) is not None


# Global lazy loader instance
lazy_loader = LazyAgentLoader()


def get_lazy_loader() -> LazyAgentLoader:
    """Get the global lazy loader instance."""
    return lazy_loader
