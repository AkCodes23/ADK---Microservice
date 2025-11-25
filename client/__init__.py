"""
ADK Microservice Client SDK

Python client library for integrating with the ADK microservice.
"""
from .adk_client import (
    ADKClient,
    ADKConversation,
    AgentResponse,
    SessionInfo,
    ask_agent
)

__version__ = "2.0.0"
__all__ = [
    "ADKClient",
    "ADKConversation",
    "AgentResponse",
    "SessionInfo",
    "ask_agent"
]
