from fastapi import FastAPI, HTTPException, Query, Body, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
import importlib
import os
import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta

from app.config import config
from app.middleware.auth import verify_auth
from app.middleware.rate_limit import rate_limiter, rate_limit_middleware
from app.middleware.timeout import TimeoutMiddleware
from app.utils.logger import setup_logger, set_request_id, get_request_id
from app.models import (
    AgentRunRequest, AgentRunResponse, AgentInfo,
    SessionCreate, SessionInfo, HealthResponse
)
from app.core.session import session_manager, SessionManagerFactory

# Import agent registry and loader
from app.core.registry import (
    AgentRegistry, AgentLoader, AgentCapability, AgentMetadata
)

try:
    from app.utils.metrics import (
        get_metrics, MetricsMiddleware,
        loaded_agents, active_sessions
    )
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False

# Memory imports
try:
    from app.memory import (
        MemoryManager, 
        MemoryManagerFactory,
        VectorMemoryFactory,
        redis_connection_manager,
        memory_metrics
    )
    MEMORY_AVAILABLE = True
except ImportError as e:
    MEMORY_AVAILABLE = False

logger = setup_logger(__name__)

# Track startup time for uptime calculation
startup_time = datetime.now(timezone.utc)

# Thread pool for running synchronous agent code
AGENT_EXECUTOR = ThreadPoolExecutor(max_workers=10, thread_name_prefix="agent_worker")

# Agent registry for plugin-based agent management
agent_registry = AgentRegistry()
agent_loader = AgentLoader(registry=agent_registry)

# Legacy in-memory registry (for backwards compatibility)
AGENTS = {}

# Health check cache
_health_cache: Dict[str, Any] = {}
_health_cache_time: Optional[datetime] = None


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Middleware to add request ID for tracing."""
    
    async def dispatch(self, request: Request, call_next) -> Response:
        # Get request ID from header or generate new one
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]
        set_request_id(request_id)
        
        response = await call_next(request)
        
        # Add request ID to response headers
        response.headers["X-Request-ID"] = request_id
        return response


async def load_agents():
    """
    Dynamically load agents from the app/agents directory.
    Uses the new AgentRegistry for plugin-based management.
    
    Note: Agents are auto-loaded when app.agents is imported.
    This function just syncs with the legacy AGENTS dict.
    """
    global AGENTS
    
    # Import app.agents to trigger auto-registration of all agents
    try:
        import app.agents
        logger.info("Agent module imported, triggering auto-registration")
    except Exception as e:
        logger.error(f"Failed to import agents module: {e}")
    
    # Sync with legacy AGENTS dict for backwards compatibility
    for agent_meta in agent_registry.list_agents():
        agent_name = agent_meta.name if hasattr(agent_meta, 'name') else agent_meta
        agent = agent_registry.get(agent_name)
        if agent:
            AGENTS[agent_name] = agent
    
    logger.info(f"Synced {len(AGENTS)} agents from registry")


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager.
    Handles startup and shutdown events.
    """
    global startup_time
    
    # Startup
    logger.info("Starting Google ADK Microservice v2.0.0...")
    startup_time = datetime.now(timezone.utc)
    
    # Validate configuration
    config.validate()
    
    # Load agents
    await load_agents()
    
    # Start rate limiter cleanup task
    rate_limiter.cleanup_task = asyncio.create_task(rate_limiter.cleanup_old_entries())
    
    # Update metrics
    if METRICS_AVAILABLE:
        loaded_agents.set(len(AGENTS))
    
    logger.info(f"Service started successfully with {len(AGENTS)} agents")
    
    yield  # Application runs here
    
    # Shutdown
    logger.info("Shutting down Google ADK Microservice...")
    
    # Cancel rate limiter cleanup task
    if rate_limiter.cleanup_task:
        rate_limiter.cleanup_task.cancel()
        try:
            await rate_limiter.cleanup_task
        except asyncio.CancelledError:
            pass
    
    # Shutdown thread pool
    AGENT_EXECUTOR.shutdown(wait=False)
    
    # Cleanup memory managers
    if MEMORY_AVAILABLE:
        try:
            await MemoryManagerFactory.shutdown_all()
            logger.info("Memory managers shutdown complete")
        except Exception as e:
            logger.error(f"Error shutting down memory: {e}")
    
    # Cleanup session managers
    try:
        await SessionManagerFactory.shutdown_all()
        logger.info("Session managers shutdown complete")
    except Exception as e:
        logger.error(f"Error shutting down sessions: {e}")


app = FastAPI(
    title="Google ADK Microservice",
    version="2.0.0",
    description="A comprehensive, production-ready microservice for Google Agent Development Kit",
    lifespan=lifespan
)

# Configure CORS based on environment
if config.is_production():
    # Production: Use specific origins from environment
    allowed_origins = os.getenv("CORS_ORIGINS", "").split(",")
    allowed_origins = [origin.strip() for origin in allowed_origins if origin.strip()]
    if not allowed_origins:
        allowed_origins = ["https://yourdomain.com"]  # Default secure origin
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )
else:
    # Development: Allow all origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,  # Cannot use credentials with wildcard
        allow_methods=["*"],
        allow_headers=["*"],
    )

# Add request ID middleware for tracing
app.add_middleware(RequestIDMiddleware)

# Add timeout middleware
app.add_middleware(TimeoutMiddleware)


async def get_cached_health() -> Optional[Dict[str, Any]]:
    """Get cached health check result if still valid."""
    global _health_cache, _health_cache_time
    
    if not config.health_check.cache_enabled:
        return None
    
    if _health_cache_time is None:
        return None
    
    cache_age = (datetime.now(timezone.utc) - _health_cache_time).total_seconds()
    if cache_age < config.health_check.cache_ttl:
        return _health_cache
    
    return None


async def set_health_cache(health: Dict[str, Any]) -> None:
    """Cache health check result."""
    global _health_cache, _health_cache_time
    
    if config.health_check.cache_enabled:
        _health_cache = health
        _health_cache_time = datetime.now(timezone.utc)


@app.get("/")
async def root():
    """Root endpoint with service information."""
    uptime = (datetime.now(timezone.utc) - startup_time).total_seconds()
    return {
        "service": "Google ADK Microservice",
        "version": "2.1.0",
        "status": "running",
        "agents": len(AGENTS),
        "registered_agents": agent_registry.count(),
        "uptime_seconds": uptime,
        "request_id": get_request_id(),
        "features": [
            "multi-agent support",
            "session management",
            "google-adk integration",
            "reasoning-module",
            "plugin-architecture",
            "production-ready"
        ]
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    uptime = (datetime.now(timezone.utc) - startup_time).total_seconds()
    return HealthResponse(
        status="healthy",
        agents_loaded=len(AGENTS),
        uptime_seconds=uptime,
        version="2.1.0"
    )

@app.get("/agents", response_model=Dict[str, List[str]])
async def list_agents():
    """List all available agents."""
    logger.debug("Listing all agents")
    return {"agents": list(AGENTS.keys())}


# =============================================================================
# Agent Registry Endpoints
# =============================================================================

@app.get("/registry/agents")
async def list_registry_agents():
    """List all agents in the registry with metadata."""
    agents_info = {}
    for name in agent_registry.list_agents():
        metadata = agent_registry.get_metadata(name)
        if metadata:
            agents_info[name] = metadata.to_dict()
    return {"agents": agents_info, "count": len(agents_info)}


@app.get("/registry/agents/{agent_name}")
async def get_registry_agent_info(agent_name: str):
    """Get detailed registry information about an agent."""
    metadata = agent_registry.get_metadata(agent_name)
    if not metadata:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found in registry")
    return metadata.to_dict()


@app.get("/registry/capabilities")
async def list_capabilities():
    """List all available agent capabilities."""
    return {
        "capabilities": [cap.value for cap in AgentCapability],
        "description": "Use these to search for agents by capability"
    }


@app.get("/registry/find/capability/{capability}")
async def find_agents_by_capability(capability: str):
    """Find agents with a specific capability."""
    try:
        cap = AgentCapability(capability)
        agents = agent_registry.find_by_capability(cap)
        return {"capability": capability, "agents": agents, "count": len(agents)}
    except ValueError:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid capability '{capability}'. Use /registry/capabilities to see valid options."
        )


@app.get("/registry/find/tag/{tag}")
async def find_agents_by_tag(tag: str):
    """Find agents with a specific tag."""
    agents = agent_registry.find_by_tag(tag)
    return {"tag": tag, "agents": agents, "count": len(agents)}


@app.post("/registry/reload/{agent_name}")
async def reload_agent(agent_name: str):
    """Reload an agent module (development mode)."""
    if config.is_production():
        raise HTTPException(status_code=403, detail="Reload not available in production")
    
    try:
        # Find the module path
        module_name = f"{agent_name}_agent" if not agent_name.endswith("_agent") else agent_name
        loaded = agent_loader.reload_module(f"app.agents.{module_name}")
        
        if loaded:
            # Update legacy AGENTS dict
            for name in loaded:
                agent = agent_registry.get(name)
                if agent:
                    AGENTS[name] = agent
            
            return {"status": "success", "reloaded": loaded}
        else:
            raise HTTPException(status_code=500, detail="Failed to reload agent")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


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


# =============================================================================
# Reasoning API Endpoints
# =============================================================================

class ReasoningRequest(BaseModel):
    """Request model for reasoning operations."""
    query: str = Field(..., description="Query to reason about")
    strategy: Optional[str] = Field(default=None, description="Reasoning strategy to use")


class ThinkRequest(BaseModel):
    """Request model for agent thinking."""
    query: str = Field(..., description="Query to think about")
    strategy: Optional[str] = Field(default="chain_of_thought", description="Reasoning strategy")


@app.get("/reasoning/strategies")
async def list_reasoning_strategies():
    """List available reasoning strategies."""
    try:
        from app.core.reasoning import ReasoningStrategy
        return {
            "strategies": [s.value for s in ReasoningStrategy],
            "default": "chain_of_thought",
            "description": {
                "chain_of_thought": "Step-by-step reasoning, making each step explicit",
                "tree_of_thought": "Explores multiple approaches and evaluates each",
                "self_reflection": "Self-critique and iterative improvement",
                "decomposition": "Breaks complex problems into sub-problems",
                "analogical": "Uses analogies to guide reasoning"
            }
        }
    except ImportError:
        raise HTTPException(status_code=501, detail="Reasoning module not available")


@app.post("/reasoning/prompt")
async def get_reasoning_prompt(request: ReasoningRequest):
    """Generate a reasoning-enhanced prompt for a query."""
    try:
        from app.core.reasoning import ThinkingEngine, ReasoningStrategy
        
        engine = ThinkingEngine()
        strategy = ReasoningStrategy(request.strategy) if request.strategy else None
        
        prompt = engine.get_reasoning_prompt(request.query, strategy=strategy)
        
        return {
            "original_query": request.query,
            "strategy": request.strategy or "auto",
            "enhanced_prompt": prompt
        }
    except ImportError:
        raise HTTPException(status_code=501, detail="Reasoning module not available")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/agents/{agent_name}/think")
async def agent_think(agent_name: str, request: ThinkRequest):
    """
    Have an agent think through a problem using structured reasoning.
    
    Returns the reasoning trace without generating a final response.
    """
    if agent_name not in AGENTS:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found")
    
    agent = AGENTS[agent_name]
    
    # Check if agent has reasoning enabled
    if not hasattr(agent, '_thinking_engine') or agent._thinking_engine is None:
        raise HTTPException(
            status_code=400, 
            detail=f"Agent '{agent_name}' does not have reasoning enabled"
        )
    
    try:
        trace = agent.think(request.query, strategy=request.strategy)
        if trace:
            return {
                "agent": agent_name,
                "trace": trace.to_dict(),
                "prompt_context": trace.to_prompt_context()
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to generate reasoning trace")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/agents/{agent_name}/reasoning-history")
async def get_agent_reasoning_history(
    agent_name: str,
    limit: int = Query(default=10, ge=1, le=100)
):
    """Get reasoning history for an agent."""
    if agent_name not in AGENTS:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found")
    
    agent = AGENTS[agent_name]
    
    if not hasattr(agent, 'get_reasoning_history'):
        raise HTTPException(
            status_code=400, 
            detail=f"Agent '{agent_name}' does not support reasoning history"
        )
    
    history = agent.get_reasoning_history(limit)
    return {"agent": agent_name, "history": history, "count": len(history)}


@app.post("/agents/{agent_name}/run", response_model=AgentRunResponse, dependencies=[Depends(verify_auth), Depends(rate_limit_middleware)])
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
        session = await session_manager.get_session(request.session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{request.session_id}' not found")
        session.add_message("user", request.input_text)
    
    try:
        logger.info(f"Running agent '{agent_name}'")
        
        # Run sync agent.run() in thread pool to avoid blocking event loop
        loop = asyncio.get_event_loop()
        response_text = await loop.run_in_executor(
            AGENT_EXECUTOR,
            lambda: agent.run(request.input_text, context=request.context)
        )
        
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
    session = await session_manager.create_session(agent_name=request.agent_name)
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
    session = await session_manager.get_session(session_id)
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
    if await session_manager.delete_session(session_id):
        return {"message": f"Session '{session_id}' deleted successfully"}
    raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

@app.get("/sessions")
async def list_sessions():
    """List all active sessions."""
    sessions = await session_manager.list_sessions()
    if METRICS_AVAILABLE:
        active_sessions.set(len(sessions))
    return {"sessions": sessions}

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    if not METRICS_AVAILABLE:
        raise HTTPException(status_code=501, detail="Metrics not available")
    return get_metrics()


# =============================================================================
# Memory API Endpoints
# =============================================================================

class MemorySearchRequest(BaseModel):
    """Request model for memory search."""
    query: str = Field(..., description="Search query")
    limit: int = Field(default=5, ge=1, le=100, description="Maximum results")
    namespace: str = Field(default="default", description="Tenant namespace")


class MemorySearchResponse(BaseModel):
    """Response model for memory search."""
    results: List[Dict[str, Any]]
    count: int
    query: str


class MemoryAddRequest(BaseModel):
    """Request model for adding to memory."""
    content: str = Field(..., description="Content to store")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Optional metadata")
    namespace: str = Field(default="default", description="Tenant namespace")


class MemoryBatchAddRequest(BaseModel):
    """Request model for batch adding to memory."""
    contents: List[str] = Field(..., description="List of contents to store")
    metadatas: Optional[List[Dict[str, Any]]] = Field(default=None, description="Optional list of metadata")
    namespace: str = Field(default="default", description="Tenant namespace")


class ToolExampleRequest(BaseModel):
    """Request model for adding tool examples."""
    tool_name: str = Field(..., description="Name of the tool")
    example: str = Field(..., description="Example usage")
    metadata: Optional[Dict[str, Any]] = Field(default=None)


class ContextRequest(BaseModel):
    """Request model for getting full context."""
    query: str = Field(..., description="Query for context retrieval")
    session_id: Optional[str] = Field(default=None, description="Session ID for episodic memory")
    tools: Optional[List[str]] = Field(default=None, description="Tool names for procedural memory")
    compress: bool = Field(default=True, description="Whether to apply compression")
    namespace: str = Field(default="default", description="Tenant namespace")


@app.get("/memory/health")
async def memory_health():
    """
    Check health of all memory components.
    Returns detailed status for Redis, ChromaDB, and procedural memory.
    Uses caching to avoid repeated expensive checks.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    # Check cache first
    cached = await get_cached_health()
    if cached:
        cached["cached"] = True
        return cached
    
    try:
        manager = await MemoryManagerFactory.get_instance()
        health = await manager.health_check()
        health["cached"] = False
        
        # Cache the result
        await set_health_cache(health)
        
        return health
    except Exception as e:
        logger.error(f"Memory health check failed: {e}")
        return {
            "status": "error",
            "error": str(e),
            "cached": False,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }


@app.post("/memory/semantic/search", response_model=MemorySearchResponse)
async def search_semantic_memory(request: MemorySearchRequest):
    """
    Search semantic (long-term) memory for relevant knowledge.
    Uses vector similarity search with optional metadata filtering.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance(namespace=request.namespace)
        results = await manager.search_knowledge(request.query, limit=request.limit)
        
        return MemorySearchResponse(
            results=results,
            count=len(results),
            query=request.query
        )
    except Exception as e:
        logger.error(f"Semantic search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/memory/semantic/add")
async def add_to_semantic_memory(request: MemoryAddRequest):
    """
    Add content to semantic (long-term) memory.
    Content is embedded and stored for later retrieval.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance(namespace=request.namespace)
        success = await manager.save_knowledge(request.content, request.metadata)
        
        if success:
            return {"status": "success", "message": "Content added to semantic memory"}
        else:
            raise HTTPException(status_code=500, detail="Failed to add content")
    except Exception as e:
        logger.error(f"Failed to add to semantic memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/memory/semantic/add-batch")
async def add_batch_to_semantic_memory(request: MemoryBatchAddRequest):
    """
    Add multiple items to semantic memory in a single batch.
    More efficient than individual adds for bulk operations.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance(namespace=request.namespace)
        success = await manager.save_knowledge_batch(request.contents, request.metadatas)
        
        if success:
            return {
                "status": "success", 
                "message": f"Added {len(request.contents)} items to semantic memory"
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to add content batch")
    except Exception as e:
        logger.error(f"Failed to add batch to semantic memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/memory/semantic/clear")
async def clear_semantic_memory(
    namespace: str = Query(default="default", description="Tenant namespace")
):
    """
    Clear all semantic memory for a namespace.
    Warning: This operation cannot be undone.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance(namespace=namespace)
        if manager.long_term:
            success = await manager.long_term.clear()
            if success:
                return {"status": "success", "message": "Semantic memory cleared"}
        
        raise HTTPException(status_code=500, detail="Failed to clear semantic memory")
    except Exception as e:
        logger.error(f"Failed to clear semantic memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memory/episodic/{session_id}")
async def get_episodic_memory(
    session_id: str,
    limit: int = Query(default=10, ge=1, le=100),
    namespace: str = Query(default="default")
):
    """
    Get episodic (conversation) memory for a session.
    Returns recent conversation history.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance(
            session_id=session_id, 
            namespace=namespace
        )
        
        if manager.short_term:
            history = await manager.short_term.search(limit=limit)
            return {
                "session_id": session_id,
                "messages": history,
                "count": len(history)
            }
        else:
            return {"session_id": session_id, "messages": [], "count": 0}
    except Exception as e:
        logger.error(f"Failed to get episodic memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/memory/episodic/{session_id}/clear")
async def clear_episodic_memory(
    session_id: str,
    namespace: str = Query(default="default")
):
    """
    Clear episodic memory for a specific session.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance(
            session_id=session_id, 
            namespace=namespace
        )
        
        success = await manager.clear_session()
        if success:
            return {"status": "success", "message": f"Episodic memory cleared for session {session_id}"}
        else:
            raise HTTPException(status_code=500, detail="Failed to clear episodic memory")
    except Exception as e:
        logger.error(f"Failed to clear episodic memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/memory/procedural/add")
async def add_tool_example(request: ToolExampleRequest):
    """
    Add a tool usage example to procedural memory.
    Examples help agents understand how to use tools effectively.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance()
        success = await manager.add_tool_example(
            request.tool_name, 
            request.example,
            request.metadata
        )
        
        if success:
            return {"status": "success", "message": f"Example added for tool '{request.tool_name}'"}
        else:
            raise HTTPException(status_code=500, detail="Failed to add tool example")
    except Exception as e:
        logger.error(f"Failed to add tool example: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memory/procedural/tools")
async def list_procedural_tools():
    """
    List all tools with procedural memory examples.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance()
        if manager.procedural:
            tools = await manager.procedural.get_tools()
            return {"tools": tools, "count": len(tools)}
        return {"tools": [], "count": 0}
    except Exception as e:
        logger.error(f"Failed to list procedural tools: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memory/procedural/{tool_name}/examples")
async def get_tool_examples(
    tool_name: str,
    limit: int = Query(default=10, ge=1, le=50)
):
    """
    Get examples for a specific tool.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance()
        if manager.procedural:
            examples = await manager.procedural.get_tool_examples([tool_name], limit=limit)
            return {
                "tool": tool_name,
                "examples": examples,
                "count": len(examples)
            }
        return {"tool": tool_name, "examples": [], "count": 0}
    except Exception as e:
        logger.error(f"Failed to get tool examples: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/memory/context")
async def get_full_context(request: ContextRequest):
    """
    Get full context from all memory sources.
    Combines semantic, episodic, and procedural memory for agent use.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance(
            session_id=request.session_id,
            namespace=request.namespace
        )
        
        context = await manager.get_full_context(
            query=request.query,
            tools=request.tools,
            compress=request.compress
        )
        
        return {
            "context": context,
            "session_id": request.session_id,
            "namespace": request.namespace
        }
    except Exception as e:
        logger.error(f"Failed to get full context: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memory/stats")
async def get_memory_stats(
    session_id: Optional[str] = Query(default=None),
    namespace: str = Query(default="default")
):
    """
    Get memory statistics including counts and health status.
    """
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance(
            session_id=session_id,
            namespace=namespace
        )
        stats = await manager.get_stats()
        return stats
    except Exception as e:
        logger.error(f"Failed to get memory stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/memory/clear-all")
async def clear_all_memory(
    namespace: str = Query(default="default"),
    confirm: bool = Query(default=False, description="Must be true to confirm deletion")
):
    """
    Clear all memory stores for a namespace.
    Requires confirmation to prevent accidental deletion.
    """
    if not confirm:
        raise HTTPException(
            status_code=400, 
            detail="Must set confirm=true to clear all memory"
        )
    
    if not MEMORY_AVAILABLE:
        raise HTTPException(status_code=501, detail="Memory module not available")
    
    try:
        manager = await MemoryManagerFactory.get_instance(namespace=namespace)
        results = await manager.clear_all()
        return {
            "status": "success",
            "message": "All memory cleared",
            "results": results
        }
    except Exception as e:
        logger.error(f"Failed to clear all memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))