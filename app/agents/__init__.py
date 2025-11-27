"""
Agents Package Initialization.

This module provides auto-discovery and registration of all agents
in the agents directory. Agents are automatically loaded and registered
with the AgentRegistry when this package is imported.

Usage:
    # Import specific agents
    from app.agents import code_assistant, research_agent
    
    # Or get from registry
    from app.core.registry import agent_registry
    agent = agent_registry.get("code_assistant")
    
    # List all available agents
    from app.agents import list_available_agents
    agents = list_available_agents()
"""
from typing import List, Dict, Any, Optional
import os
import importlib
from pathlib import Path

from app.utils.logger import setup_logger
from app.core.registry import AgentRegistry, AgentLoader, AgentCapability

logger = setup_logger(__name__)

# Global registry and loader instances
_registry = AgentRegistry()
_loader = AgentLoader(registry=_registry)

# Track loaded agents
_loaded_agents: Dict[str, Any] = {}
_load_errors: Dict[str, str] = {}


def _discover_agents() -> List[str]:
    """Discover all agent modules in the agents directory."""
    agents_dir = Path(__file__).parent
    agent_files = []
    
    for file_path in agents_dir.glob("*_agent.py"):
        if not file_path.name.startswith("_"):
            agent_files.append(file_path.stem)
    
    return sorted(agent_files)


def _load_agent(module_name: str) -> Optional[Any]:
    """Load a single agent module."""
    try:
        full_module = f"app.agents.{module_name}"
        module = importlib.import_module(full_module)
        
        if hasattr(module, 'agent'):
            agent = module.agent
            agent_name = getattr(agent, 'name', module_name.replace('_agent', ''))
            
            # Register with the registry
            _registry.register(agent)
            _loaded_agents[agent_name] = agent
            
            logger.debug(f"Loaded agent: {agent_name}")
            return agent
        else:
            logger.warning(f"Module {module_name} has no 'agent' attribute")
            return None
            
    except Exception as e:
        error_msg = str(e)
        _load_errors[module_name] = error_msg
        logger.error(f"Failed to load agent {module_name}: {error_msg}")
        return None


def load_all_agents() -> Dict[str, Any]:
    """
    Load all agents from the agents directory.
    
    Returns:
        Dictionary of agent_name -> agent instance
    """
    agent_modules = _discover_agents()
    
    for module_name in agent_modules:
        if module_name not in _loaded_agents:
            _load_agent(module_name)
    
    logger.info(f"Loaded {len(_loaded_agents)} agents, {len(_load_errors)} errors")
    return _loaded_agents.copy()


def get_agent(name: str) -> Optional[Any]:
    """
    Get an agent by name.
    
    Args:
        name: The agent name (e.g., 'code_assistant')
        
    Returns:
        The agent instance or None if not found
    """
    # Check already loaded agents
    if name in _loaded_agents:
        return _loaded_agents[name]
    
    # Try to load if not already loaded
    module_name = f"{name}_agent" if not name.endswith("_agent") else name
    agent = _load_agent(module_name)
    
    return agent


def list_available_agents() -> List[str]:
    """
    List all available agent names.
    
    Returns:
        List of agent names
    """
    return list(_loaded_agents.keys())


def list_agent_modules() -> List[str]:
    """
    List all agent module names in the directory.
    
    Returns:
        List of module names (without .py extension)
    """
    return _discover_agents()


def get_agent_info(name: str) -> Optional[Dict[str, Any]]:
    """
    Get detailed information about an agent.
    
    Args:
        name: The agent name
        
    Returns:
        Dictionary with agent metadata or None
    """
    agent = get_agent(name)
    if agent:
        return {
            "name": getattr(agent, 'name', name),
            "description": getattr(agent, 'description', ''),
            "model": getattr(agent, 'model', 'unknown'),
            "tools": [getattr(t, '__name__', str(t)) for t in getattr(agent, 'tools', [])],
            "sub_agents": [getattr(a, 'name', str(a)) for a in getattr(agent, 'sub_agents', [])],
            "has_reasoning": hasattr(agent, '_thinking_engine') and agent._thinking_engine is not None
        }
    return None


def get_all_agent_info() -> Dict[str, Dict[str, Any]]:
    """
    Get information about all loaded agents.
    
    Returns:
        Dictionary mapping agent names to their info
    """
    return {name: get_agent_info(name) for name in _loaded_agents}


def get_load_errors() -> Dict[str, str]:
    """
    Get any errors that occurred during agent loading.
    
    Returns:
        Dictionary mapping module names to error messages
    """
    return _load_errors.copy()


def reload_agent(name: str) -> Optional[Any]:
    """
    Reload an agent module.
    
    Useful for development to pick up changes without restarting.
    
    Args:
        name: The agent name to reload
        
    Returns:
        The reloaded agent or None if failed
    """
    module_name = f"{name}_agent" if not name.endswith("_agent") else name
    full_module = f"app.agents.{module_name}"
    
    try:
        # Remove from loaded agents
        if name in _loaded_agents:
            _registry.deregister(name)
            del _loaded_agents[name]
        
        # Reload the module
        if full_module in importlib.sys.modules:
            importlib.reload(importlib.sys.modules[full_module])
        
        # Load again
        return _load_agent(module_name)
        
    except Exception as e:
        logger.error(f"Failed to reload agent {name}: {e}")
        return None


def find_agents_by_capability(capability: str) -> List[str]:
    """
    Find agents with a specific capability.
    
    Args:
        capability: Capability name (e.g., 'web_search', 'code_generation')
        
    Returns:
        List of agent names with that capability
    """
    try:
        cap = AgentCapability(capability)
        return _registry.find_by_capability(cap)
    except ValueError:
        logger.warning(f"Unknown capability: {capability}")
        return []


def find_agents_by_tag(tag: str) -> List[str]:
    """
    Find agents with a specific tag.
    
    Args:
        tag: Tag to search for
        
    Returns:
        List of agent names with that tag
    """
    return _registry.find_by_tag(tag)


# Registry access
def get_registry() -> AgentRegistry:
    """Get the global agent registry instance."""
    return _registry


# Convenience exports
__all__ = [
    # Functions
    'load_all_agents',
    'get_agent',
    'list_available_agents',
    'list_agent_modules',
    'get_agent_info',
    'get_all_agent_info',
    'get_load_errors',
    'reload_agent',
    'find_agents_by_capability',
    'find_agents_by_tag',
    'get_registry',
    
    # Classes (re-exported for convenience)
    'AgentRegistry',
    'AgentCapability',
]

# Auto-load agents on import (can be disabled by setting env var)
if os.getenv("ADK_AUTO_LOAD_AGENTS", "true").lower() == "true":
    load_all_agents()
