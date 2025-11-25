"""
ADK Microservice Python Client SDK
Easy integration with the ADK microservice from any Python application.
"""
import requests
from typing import Dict, Any, List, Optional
from dataclasses import dataclass


@dataclass
class AgentResponse:
    """Response from agent execution."""
    agent_name: str
    response: str
    status: str
    session_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class SessionInfo:
    """Session information."""
    session_id: str
    agent_name: Optional[str]
    created_at: str
    last_accessed: str
    message_count: int


class ADKClient:
    """
    Client for interacting with ADK Microservice.
    
    Example:
        >>> client = ADKClient("http://localhost:8080")
        >>> response = client.run_agent("researcher", "What is AI?")
        >>> print(response.response)
    """
    
    def __init__(self, base_url: str = "http://localhost:8080", api_key: Optional[str] = None):
        """
        Initialize the ADK client.
        
        Args:
            base_url: Base URL of the ADK microservice
            api_key: Optional API key for authentication
        """
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.session = requests.Session()
        
        if api_key:
            self.session.headers.update({"X-API-Key": api_key})
    
    def get_service_info(self) -> Dict[str, Any]:
        """Get service information."""
        response = self.session.get(f"{self.base_url}/")
        response.raise_for_status()
        return response.json()
    
    def health_check(self) -> Dict[str, Any]:
        """Check service health."""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def list_agents(self) -> List[str]:
        """List all available agents."""
        response = self.session.get(f"{self.base_url}/agents")
        response.raise_for_status()
        return response.json()["agents"]
    
    def get_agent_info(self, agent_name: str) -> Dict[str, Any]:
        """Get detailed information about an agent."""
        response = self.session.get(f"{self.base_url}/agents/{agent_name}")
        response.raise_for_status()
        return response.json()
    
    def run_agent(
        self,
        agent_name: str,
        input_text: str,
        context: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None
    ) -> AgentResponse:
        """
        Execute an agent.
        
        Args:
            agent_name: Name of the agent to run
            input_text: Input prompt for the agent
            context: Optional context dictionary
            session_id: Optional session ID for conversation continuity
            
        Returns:
            AgentResponse object with the agent's response
        """
        payload = {
            "input_text": input_text,
            "context": context or {},
        }
        
        if session_id:
            payload["session_id"] = session_id
        
        response = self.session.post(
            f"{self.base_url}/agents/{agent_name}/run",
            json=payload
        )
        response.raise_for_status()
        data = response.json()
        
        return AgentResponse(
            agent_name=data["agent_name"],
            response=data["response"],
            status=data["status"],
            session_id=data.get("session_id"),
            metadata=data.get("metadata")
        )
    
    def create_session(self, agent_name: Optional[str] = None) -> SessionInfo:
        """Create a new conversation session."""
        payload = {}
        if agent_name:
            payload["agent_name"] = agent_name
        
        response = self.session.post(f"{self.base_url}/sessions", json=payload)
        response.raise_for_status()
        data = response.json()
        
        return SessionInfo(**data)
    
    def get_session(self, session_id: str) -> SessionInfo:
        """Get session information."""
        response = self.session.get(f"{self.base_url}/sessions/{session_id}")
        response.raise_for_status()
        data = response.json()
        
        return SessionInfo(**data)
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session."""
        response = self.session.delete(f"{self.base_url}/sessions/{session_id}")
        response.raise_for_status()
        return True
    
    def list_sessions(self) -> List[str]:
        """List all active sessions."""
        response = self.session.get(f"{self.base_url}/sessions")
        response.raise_for_status()
        return response.json()["sessions"]


class ADKConversation:
    """
    High-level conversation interface with automatic session management.
    
    Example:
        >>> conversation = ADKConversation(client, "researcher")
        >>> conversation.send("What is quantum computing?")
        >>> conversation.send("Tell me more about qubits")
    """
    
    def __init__(self, client: ADKClient, agent_name: str):
        """
        Initialize a conversation.
        
        Args:
            client: ADKClient instance
            agent_name: Name of the agent to converse with
        """
        self.client = client
        self.agent_name = agent_name
        self.session = client.create_session(agent_name)
    
    def send(self, message: str, context: Optional[Dict[str, Any]] = None) -> str:
        """
        Send a message in the conversation.
        
        Args:
            message: Message to send
            context: Optional context
            
        Returns:
            Agent's response text
        """
        response = self.client.run_agent(
            self.agent_name,
            message,
            context=context,
            session_id=self.session.session_id
        )
        return response.response
    
    def get_history(self) -> SessionInfo:
        """Get conversation history."""
        return self.client.get_session(self.session.session_id)
    
    def end(self):
        """End the conversation and cleanup."""
        self.client.delete_session(self.session.session_id)


# Convenience function for quick agent execution
def ask_agent(
    agent_name: str,
    question: str,
    base_url: str = "http://localhost:8080",
    api_key: Optional[str] = None
) -> str:
    """
    Quick helper to ask an agent a single question.
    
    Args:
        agent_name: Name of the agent
        question: Question to ask
        base_url: Service URL
        api_key: Optional API key
        
    Returns:
        Agent's response text
    """
    client = ADKClient(base_url, api_key)
    response = client.run_agent(agent_name, question)
    return response.response
