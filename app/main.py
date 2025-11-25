from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any, List
import importlib
import os
from datetime import datetime

from app.config import config
from app.utils.logger import setup_logger
from app.models import (
    AgentRunRequest, AgentRunResponse, AgentInfo,
    SessionCreate, SessionInfo, HealthResponse
)
from app.core.session import session_manager
try:
    from app.utils.metrics import (
        get_metrics, MetricsMiddleware,
        loaded_agents, active_sessions
    )
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    logger.warning("Prometheus metrics not available")

logger = setup_logger(__name__)

# Track startup time for uptime calculation
startup_time = datetime.utcnow()

app = FastAPI(
    title="Google ADK Microservice",
    version="2.0.0",
    description="A comprehensive, production-ready microservice for Google Agent Development Kit"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory registry of agents
AGENTS = {}

@app.on_event("startup")
async def startup_event():
    """Initialize application on startup."""
    logger.info("Starting Google ADK Microservice v2.0.0...")
    
    # Validate configuration
    config.validate()
    
    # Load agents
    await load_agents()
    
    # Update metrics
    if METRICS_AVAILABLE:
        loaded_agents.set(len(AGENTS))
    
    logger.info(f"Service started successfully with {len(AGENTS)} agents")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down Google ADK Microservice...")

async def load_agents():
    """Dynamically load agents from the app/agents directory."""
    agents_dir = os.path.join(os.path.dirname(__file__), "agents")
    if not os.path.exists(agents_dir):
        logger.warning(f"Agents directory not found: {agents_dir}")
        return

    for filename in os.listdir(agents_dir):
        if filename.endswith("_agent.py"):
            module_name = f"app.agents.{filename[:-3]}"
            try:
                module = importlib.import_module(module_name)
                if hasattr(module, "agent"):
                    agent_name = filename[:-9]  # remove _agent.py
                    AGENTS[agent_name] = module.agent
                    logger.info(f"Loaded agent: {agent_name}")
                else:
                    logger.warning(f"Module {module_name} has no 'agent' attribute")
            except Exception as e:
                logger.error(f"Failed to load agent {filename}: {e}")

@app.get("/")
async def root():
    """Root endpoint with service information."""
    uptime = (datetime.utcnow() - startup_time).total_seconds()
    return {
        "service": "Google ADK Microservice",
        "version": "2.0.0",
        "status": "running",
        "agents": len(AGENTS),
        "uptime_seconds": uptime,
        "features": [
            "multi-agent support",
            "session management",
            "google-adk integration",
            "production-ready"
        ]
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    uptime = (datetime.utcnow() - startup_time).total_seconds()
    return HealthResponse(
        status="healthy",
        agents_loaded=len(AGENTS),
        uptime_seconds=uptime,
        version="2.0.0"
    )

@app.get("/agents", response_model=Dict[str, List[str]])
async def list_agents():
    """List all available agents."""
    logger.debug("Listing all agents")
    return {"agents": list(AGENTS.keys())}

@app.get("/agents/{agent_name}", response_model=AgentInfo)
async def get_agent_info(agent_name: str):
    """Get detailed information about a specific agent."""
    if agent_name not in AGENTS:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found")
    
    agent = AGENTS[agent_name]
    
    # Extract agent information
    tools = [tool.__name__ if hasattr(tool, '__name__') else str(tool) for tool in getattr(agent, 'tools', [])]
    sub_agents = [sa.name if hasattr(sa, 'name') else str(sa) for sa in getattr(agent, 'sub_agents', [])]
    
    return AgentInfo(
        name=agent.name,
        description=getattr(agent, 'description', f"Agent {agent.name}"),
        model=getattr(agent, 'model', 'unknown'),
        tools=tools,
        sub_agents=sub_agents
    )

@app.post("/agents/{agent_name}/run", response_model=AgentRunResponse)
async def run_agent(agent_name: str, request: AgentRunRequest):
    """
    Execute a specific agent with the given input.
    
    Args:
        agent_name: Name of the agent to run
        request: Request containing input_text and optional context/session
        
    Returns:
        Agent's response
    """
    if agent_name not in AGENTS:
        logger.warning(f"Agent not found: {agent_name}")
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found")
    
    agent = AGENTS[agent_name]
    
    # Handle session
    session = None
    if request.session_id:
        session = session_manager.get_session(request.session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{request.session_id}' not found")
        session.add_message("user", request.input_text)
    
    try:
        logger.info(f"Running agent '{agent_name}'")
        response_text = agent.run(request.input_text, context=request.context)
        
        # Add to session if exists
        if session:
            session.add_message("assistant", response_text)
        
        return AgentRunResponse(
            agent_name=agent_name,
            response=response_text,
            status="success",
            session_id=request.session_id,
            metadata={
                "model": getattr(agent, 'model', 'unknown'),
                "tools_count": len(getattr(agent, 'tools', []))
            }
        )
    except Exception as e:
        logger.error(f"Error running agent '{agent_name}': {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error executing agent '{agent_name}': {str(e)}"
        )

# Session management endpoints
@app.post("/sessions", response_model=SessionInfo)
async def create_session(request: SessionCreate):
    """Create a new conversation session."""
    session = session_manager.create_session(agent_name=request.agent_name)
    return SessionInfo(
        session_id=session.session_id,
        agent_name=session.agent_name,
        created_at=session.created_at.isoformat(),
        last_accessed=session.last_accessed.isoformat(),
        message_count=len(session.messages)
    )

@app.get("/sessions/{session_id}", response_model=SessionInfo)
async def get_session(session_id: str):
    """Get session information."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    
    return SessionInfo(
        session_id=session.session_id,
        agent_name=session.agent_name,
        created_at=session.created_at.isoformat(),
        last_accessed=session.last_accessed.isoformat(),
        message_count=len(session.messages)
    )

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session."""
    if session_manager.delete_session(session_id):
        return {"message": f"Session '{session_id}' deleted successfully"}
    raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

@app.get("/sessions")
async def list_sessions():
    """List all active sessions."""
    if METRICS_AVAILABLE:
        active_sessions.set(len(session_manager.list_sessions()))
    return {"sessions": session_manager.list_sessions()}

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    if not METRICS_AVAILABLE:
        raise HTTPException(status_code=501, detail="Metrics not available")
    return get_metrics()


