from typing import Callable, Dict, Any
import functools

class ToolRegistry:
    """
    Registry for ADK tools.
    """
    def __init__(self):
        self._tools: Dict[str, Callable] = {}

    def register(self, name: str = None):
        """
        Decorator to register a function as a tool.
        """
        def decorator(func: Callable):
            tool_name = name or func.__name__
            self._tools[tool_name] = func
            return func
        return decorator

    def get_tool(self, name: str) -> Callable:
        return self._tools.get(name)

    def get_all_tools(self) -> Dict[str, Callable]:
        return self._tools

# Global registry instance
registry = ToolRegistry()

def tool(name: str = None):
    """
    Public decorator for defining tools.
    """
    return registry.register(name)
