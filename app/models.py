from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
from datetime import datetime


class AgentRunRequest(BaseModel):
    """Request model for running an agent."""
    input_text: str = Field(..., description="The input text/prompt for the agent", min_length=1)
    context: Optional[Dict[str, Any]] = Field(default={}, description="Optional context for the agent")
    session_id: Optional[str] = Field(None, description="Session ID for conversation continuity")
    stream: Optional[bool] = Field(False, description="Whether to stream the response")


class AgentRunResponse(BaseModel):
    """Response model for agent execution."""
    agent_name: str
    response: str
    status: str = "success"
    session_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = {}


class AgentInfo(BaseModel):
    """Information about an agent."""
    name: str
    description: str
    model: str
    tools: List[str] = []
    sub_agents: List[str] = []


class SessionCreate(BaseModel):
    """Request to create a new session."""
    agent_name: Optional[str] = None


class SessionInfo(BaseModel):
    """Session information."""
    session_id: str
    agent_name: Optional[str]
    created_at: str
    last_accessed: str
    message_count: int


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str
    detail: str
    status_code: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    agents_loaded: int
    uptime_seconds: float
    version: str
