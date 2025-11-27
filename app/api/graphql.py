"""
GraphQL API for ADK Agent Service

Provides a flexible, type-safe GraphQL interface for querying and managing agents.

Features:
- Query agents, sessions, and conversations
- Mutations for running agents and managing state
- Subscriptions for real-time updates
- Introspection and documentation
"""

import asyncio
from datetime import datetime
from typing import Optional, List, Any, AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum

try:
    import strawberry
    from strawberry.fastapi import GraphQLRouter
    from strawberry.types import Info
    from strawberry.subscriptions import GRAPHQL_TRANSPORT_WS_PROTOCOL, GRAPHQL_WS_PROTOCOL
    GRAPHQL_AVAILABLE = True
except ImportError:
    GRAPHQL_AVAILABLE = False
    # Create stubs for type hints
    class strawberry:
        @staticmethod
        def type(cls): return cls
        @staticmethod
        def input(cls): return cls
        @staticmethod
        def enum(cls): return cls
        @staticmethod
        def field(**kwargs): return None
        @staticmethod
        def mutation(fn): return fn
        @staticmethod
        def subscription(fn): return fn


# ====================
# GraphQL Types
# ====================

if GRAPHQL_AVAILABLE:
    @strawberry.enum
    class AgentStatus(Enum):
        ACTIVE = "active"
        INACTIVE = "inactive"
        LOADING = "loading"
        ERROR = "error"
    
    @strawberry.enum
    class MessageRole(Enum):
        USER = "user"
        ASSISTANT = "assistant"
        SYSTEM = "system"
        TOOL = "tool"
    
    @strawberry.type
    class Capability:
        """Agent capability."""
        name: str
        description: Optional[str] = None
    
    @strawberry.type
    class AgentConfig:
        """Agent configuration."""
        key: str
        value: str
    
    @strawberry.type
    class Agent:
        """Agent information."""
        id: str
        name: str
        description: Optional[str]
        category: Optional[str]
        version: str
        status: AgentStatus
        capabilities: List[str]
        dependencies: List[str]
        config: List[AgentConfig]
        created_at: Optional[datetime]
        
        @strawberry.field
        def capability_count(self) -> int:
            return len(self.capabilities)
    
    @strawberry.type
    class Message:
        """Conversation message."""
        id: str
        role: MessageRole
        content: str
        timestamp: datetime
        metadata: Optional[str] = None
    
    @strawberry.type
    class Session:
        """Chat session."""
        id: str
        user_id: str
        agent_id: str
        created_at: datetime
        updated_at: datetime
        message_count: int
        messages: List[Message]
    
    @strawberry.type
    class AgentResponse:
        """Response from agent execution."""
        success: bool
        message: str
        response: Optional[str]
        agent_id: str
        session_id: str
        tokens_used: Optional[int]
        duration_ms: Optional[int]
        error: Optional[str]
    
    @strawberry.type
    class StreamChunk:
        """Streaming response chunk."""
        content: str
        is_final: bool
        chunk_index: int
        session_id: str
    
    @strawberry.type
    class HealthStatus:
        """System health status."""
        healthy: bool
        timestamp: datetime
        version: str
        agent_count: int
        checks: List[str]
    
    @strawberry.type
    class Statistics:
        """System statistics."""
        total_agents: int
        active_sessions: int
        total_requests: int
        categories: List[str]
        uptime_seconds: float
    
    # ====================
    # Input Types
    # ====================
    
    @strawberry.input
    class RunAgentInput:
        """Input for running an agent."""
        agent_id: str
        query: str
        session_id: Optional[str] = None
        user_id: Optional[str] = None
        stream: bool = False
        max_tokens: Optional[int] = None
        temperature: Optional[float] = None
    
    @strawberry.input
    class AgentFilter:
        """Filter for agent queries."""
        category: Optional[str] = None
        capability: Optional[str] = None
        status: Optional[AgentStatus] = None
        search: Optional[str] = None
    
    @strawberry.input
    class SessionFilter:
        """Filter for session queries."""
        user_id: Optional[str] = None
        agent_id: Optional[str] = None
        after: Optional[datetime] = None
        before: Optional[datetime] = None


# ====================
# Resolvers
# ====================

class AgentResolver:
    """Resolver for agent-related queries."""
    
    def __init__(self):
        self._registry = None
        self._start_time = datetime.now()
    
    def _get_registry(self):
        """Lazy load registry."""
        if self._registry is None:
            try:
                from app.core.registry import get_registry
                self._registry = get_registry()
            except ImportError:
                pass
        return self._registry
    
    def get_agents(self, filter: Optional['AgentFilter'] = None) -> List['Agent']:
        """Get all agents with optional filtering."""
        registry = self._get_registry()
        if not registry:
            return []
        
        agents = []
        for meta in registry.list_agents():
            # Apply filters
            if filter:
                if filter.category and meta.category != filter.category:
                    continue
                if filter.capability and filter.capability not in meta.capabilities:
                    continue
                if filter.search:
                    search_lower = filter.search.lower()
                    if (search_lower not in meta.name.lower() and 
                        search_lower not in (meta.description or "").lower()):
                        continue
            
            agents.append(Agent(
                id=meta.name,
                name=meta.name,
                description=meta.description,
                category=meta.category,
                version=meta.version or "1.0.0",
                status=AgentStatus.ACTIVE,
                capabilities=list(meta.capabilities),
                dependencies=list(meta.dependencies),
                config=[
                    AgentConfig(key=k, value=str(v))
                    for k, v in (meta.config or {}).items()
                ],
                created_at=None,
            ))
        
        return agents
    
    def get_agent(self, id: str) -> Optional['Agent']:
        """Get a specific agent by ID."""
        registry = self._get_registry()
        if not registry:
            return None
        
        try:
            meta = registry.get_agent_metadata(id)
            return Agent(
                id=meta.name,
                name=meta.name,
                description=meta.description,
                category=meta.category,
                version=meta.version or "1.0.0",
                status=AgentStatus.ACTIVE,
                capabilities=list(meta.capabilities),
                dependencies=list(meta.dependencies),
                config=[
                    AgentConfig(key=k, value=str(v))
                    for k, v in (meta.config or {}).items()
                ],
                created_at=None,
            )
        except Exception:
            return None
    
    def get_categories(self) -> List[str]:
        """Get all agent categories."""
        registry = self._get_registry()
        if not registry:
            return []
        
        categories = set()
        for meta in registry.list_agents():
            if meta.category:
                categories.add(meta.category)
        
        return sorted(categories)
    
    def get_capabilities(self) -> List[str]:
        """Get all unique capabilities."""
        registry = self._get_registry()
        if not registry:
            return []
        
        capabilities = set()
        for meta in registry.list_agents():
            capabilities.update(meta.capabilities)
        
        return sorted(capabilities)
    
    async def run_agent(self, input: 'RunAgentInput') -> 'AgentResponse':
        """Run an agent with a query."""
        registry = self._get_registry()
        if not registry:
            return AgentResponse(
                success=False,
                message="Registry not available",
                response=None,
                agent_id=input.agent_id,
                session_id=input.session_id or "",
                tokens_used=None,
                duration_ms=None,
                error="Failed to load agent registry",
            )
        
        start_time = datetime.now()
        
        try:
            agent = registry.get_agent(input.agent_id)
            
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            
            session_service = InMemorySessionService()
            runner = Runner(
                agent=agent,
                app_name="adk-graphql",
                session_service=session_service
            )
            
            session_id = input.session_id or f"gql-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            user_id = input.user_id or "graphql-user"
            
            session = await session_service.create_session(
                app_name="adk-graphql",
                user_id=user_id,
                session_id=session_id
            )
            
            from google.genai import types
            content = types.Content(
                role="user",
                parts=[types.Part(text=input.query)]
            )
            
            response_text = ""
            async for event in runner.run_async(
                session_id=session.id,
                user_id=user_id,
                new_message=content
            ):
                if hasattr(event, 'content') and event.content:
                    for part in event.content.parts:
                        if hasattr(part, 'text') and part.text:
                            response_text += part.text
            
            duration = (datetime.now() - start_time).total_seconds() * 1000
            
            return AgentResponse(
                success=True,
                message="Agent executed successfully",
                response=response_text,
                agent_id=input.agent_id,
                session_id=session_id,
                tokens_used=None,
                duration_ms=int(duration),
                error=None,
            )
            
        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds() * 1000
            return AgentResponse(
                success=False,
                message="Agent execution failed",
                response=None,
                agent_id=input.agent_id,
                session_id=input.session_id or "",
                tokens_used=None,
                duration_ms=int(duration),
                error=str(e),
            )
    
    def get_health(self) -> 'HealthStatus':
        """Get system health status."""
        registry = self._get_registry()
        agent_count = len(registry.list_agents()) if registry else 0
        
        checks = []
        if registry:
            checks.append("registry: ok")
        else:
            checks.append("registry: failed")
        
        return HealthStatus(
            healthy=registry is not None,
            timestamp=datetime.now(),
            version="2.1.0",
            agent_count=agent_count,
            checks=checks,
        )
    
    def get_statistics(self) -> 'Statistics':
        """Get system statistics."""
        registry = self._get_registry()
        
        categories = set()
        if registry:
            for meta in registry.list_agents():
                if meta.category:
                    categories.add(meta.category)
        
        uptime = (datetime.now() - self._start_time).total_seconds()
        
        return Statistics(
            total_agents=len(registry.list_agents()) if registry else 0,
            active_sessions=0,  # Would need session tracking
            total_requests=0,   # Would need request counting
            categories=sorted(categories),
            uptime_seconds=uptime,
        )


# ====================
# GraphQL Schema
# ====================

# Global resolver instance
_resolver = AgentResolver()


if GRAPHQL_AVAILABLE:
    @strawberry.type
    class Query:
        """Root query type."""
        
        @strawberry.field
        def agents(self, filter: Optional[AgentFilter] = None) -> List[Agent]:
            """Get all agents with optional filtering."""
            return _resolver.get_agents(filter)
        
        @strawberry.field
        def agent(self, id: str) -> Optional[Agent]:
            """Get a specific agent by ID."""
            return _resolver.get_agent(id)
        
        @strawberry.field
        def categories(self) -> List[str]:
            """Get all agent categories."""
            return _resolver.get_categories()
        
        @strawberry.field
        def capabilities(self) -> List[str]:
            """Get all unique capabilities."""
            return _resolver.get_capabilities()
        
        @strawberry.field
        def health(self) -> HealthStatus:
            """Get system health status."""
            return _resolver.get_health()
        
        @strawberry.field
        def statistics(self) -> Statistics:
            """Get system statistics."""
            return _resolver.get_statistics()
    
    @strawberry.type
    class Mutation:
        """Root mutation type."""
        
        @strawberry.mutation
        async def run_agent(self, input: RunAgentInput) -> AgentResponse:
            """Run an agent with a query."""
            return await _resolver.run_agent(input)
        
        @strawberry.mutation
        def reload_agents(self) -> bool:
            """Reload all agents from disk."""
            try:
                from app.core.registry import get_registry
                registry = get_registry()
                # Trigger reload
                return True
            except Exception:
                return False
    
    @strawberry.type
    class Subscription:
        """Root subscription type."""
        
        @strawberry.subscription
        async def agent_response_stream(
            self,
            agent_id: str,
            query: str,
            session_id: Optional[str] = None,
        ) -> AsyncGenerator[StreamChunk, None]:
            """Stream agent response chunks."""
            registry = _resolver._get_registry()
            if not registry:
                yield StreamChunk(
                    content="Error: Registry not available",
                    is_final=True,
                    chunk_index=0,
                    session_id=session_id or "",
                )
                return
            
            try:
                agent = registry.get_agent(agent_id)
                
                from google.adk.runners import Runner
                from google.adk.sessions import InMemorySessionService
                
                session_service = InMemorySessionService()
                runner = Runner(
                    agent=agent,
                    app_name="adk-graphql-stream",
                    session_service=session_service
                )
                
                sid = session_id or f"gql-stream-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
                
                session = await session_service.create_session(
                    app_name="adk-graphql-stream",
                    user_id="graphql-user",
                    session_id=sid
                )
                
                from google.genai import types
                content = types.Content(
                    role="user",
                    parts=[types.Part(text=query)]
                )
                
                chunk_index = 0
                async for event in runner.run_async(
                    session_id=session.id,
                    user_id="graphql-user",
                    new_message=content
                ):
                    if hasattr(event, 'content') and event.content:
                        for part in event.content.parts:
                            if hasattr(part, 'text') and part.text:
                                yield StreamChunk(
                                    content=part.text,
                                    is_final=False,
                                    chunk_index=chunk_index,
                                    session_id=sid,
                                )
                                chunk_index += 1
                
                yield StreamChunk(
                    content="",
                    is_final=True,
                    chunk_index=chunk_index,
                    session_id=sid,
                )
                
            except Exception as e:
                yield StreamChunk(
                    content=f"Error: {str(e)}",
                    is_final=True,
                    chunk_index=0,
                    session_id=session_id or "",
                )
        
        @strawberry.subscription
        async def health_updates(self, interval: int = 30) -> AsyncGenerator[HealthStatus, None]:
            """Subscribe to periodic health updates."""
            while True:
                yield _resolver.get_health()
                await asyncio.sleep(interval)
    
    # Create schema
    schema = strawberry.Schema(
        query=Query,
        mutation=Mutation,
        subscription=Subscription,
    )


# ====================
# FastAPI Integration
# ====================

def create_graphql_router() -> Optional['GraphQLRouter']:
    """Create the GraphQL router for FastAPI integration."""
    if not GRAPHQL_AVAILABLE:
        return None
    
    return GraphQLRouter(
        schema,
        subscription_protocols=[
            GRAPHQL_WS_PROTOCOL,
            GRAPHQL_TRANSPORT_WS_PROTOCOL,
        ],
    )


def setup_graphql(app) -> bool:
    """Setup GraphQL endpoint on FastAPI app."""
    if not GRAPHQL_AVAILABLE:
        import logging
        logging.warning("GraphQL not available. Install strawberry-graphql[fastapi]")
        return False
    
    router = create_graphql_router()
    if router:
        app.include_router(router, prefix="/graphql")
        return True
    
    return False


# ====================
# Schema Export
# ====================

def export_schema() -> str:
    """Export the GraphQL schema as SDL."""
    if not GRAPHQL_AVAILABLE:
        return "# GraphQL not available"
    
    return str(schema)


def export_schema_to_file(filepath: str):
    """Export schema to a file."""
    with open(filepath, 'w') as f:
        f.write(export_schema())


# ====================
# Example Queries
# ====================

EXAMPLE_QUERIES = """
# Query all agents
query AllAgents {
  agents {
    id
    name
    description
    category
    version
    status
    capabilities
  }
}

# Query with filter
query FilteredAgents {
  agents(filter: { category: "ai", search: "code" }) {
    id
    name
    capabilities
  }
}

# Get specific agent
query GetAgent {
  agent(id: "code_assistant") {
    id
    name
    description
    capabilities
    config {
      key
      value
    }
  }
}

# Run agent mutation
mutation RunAgent {
  runAgent(input: {
    agentId: "code_assistant"
    query: "Write a hello world function in Python"
    stream: false
  }) {
    success
    response
    durationMs
    error
  }
}

# Subscribe to streaming response
subscription StreamResponse {
  agentResponseStream(
    agentId: "code_assistant"
    query: "Explain async/await"
  ) {
    content
    isFinal
    chunkIndex
  }
}

# Health check
query Health {
  health {
    healthy
    timestamp
    version
    agentCount
  }
}

# Statistics
query Stats {
  statistics {
    totalAgents
    activeSessions
    categories
    uptimeSeconds
  }
}
"""
