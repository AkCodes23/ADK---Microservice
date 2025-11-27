# Microservice Architecture

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                    CLIENT APPLICATIONS                        │
│  (Python, JavaScript, Mobile, Other Microservices)          │
└─────────────────────────┬────────────────────────────────────┘
                          │
         ┌────────────────┼────────────────┐
         │                │                │
    Python SDK       REST API          WebHooks
    (adk_client)     (HTTP/JSON)       (Future)
         │                │                │
         └────────────────┼────────────────┘
                          │
         ┌────────────────▼────────────────┐
         │      API Gateway / Load Balancer │
         │         (Kubernetes/ALB)          │
         └────────────────┬────────────────┘
                          │
         ┌────────────────▼────────────────┐
         │     ADK Microservice (FastAPI)   │
         │  ┌──────────────────────────┐    │
         │  │   Middleware Layer        │    │
         │  │  • Authentication         │    │
         │  │  • Rate Limiting          │    │
         │  │  • Logging                │    │
         │  │  • CORS                   │    │
         │  └──────────────────────────┘    │
         │  ┌──────────────────────────┐    │
         │  │   API Endpoints (v2.1)   │    │
         │  │  • Agent Operations       │    │
         │  │  • Session Management     │    │
         │  │  • Health & Metrics       │    │
         │  │  • Registry Management    │    │
         │  │  • Reasoning API          │    │
         │  └──────────────────────────┘    │
         │  ┌──────────────────────────┐    │
         │  │   Core Services          │    │
         │  │  • Agent Wrapper         │    │
         │  │  • Session Manager       │    │
         │  │  • Tool Registry         │    │
         │  │  • Agent Registry        │    │
         │  │  • Reasoning Engine      │    │
         │  └──────────────────────────┘    │
         │  ┌──────────────────────────┐    │
         │  │   Agents (23+)           │    │
         │  │  • Auto-discovered       │    │
         │  │  • Plugin-based          │    │
         │  │  • Hot-reloadable        │    │
         │  └──────────────────────────┘    │
         └────────────────┬────────────────┘
                          │
         ┌────────────────▼────────────────┐
         │     External Services            │
         │  • Google ADK (Gemini)          │
         │  • Prometheus (Metrics)          │
         │  • Redis (Sessions/Memory)       │
         │  • ChromaDB (Vector Store)       │
         └──────────────────────────────────┘
```

## New in v2.1: Plugin Architecture & Reasoning

### Agent Registry System
The new Agent Registry provides a plugin-based architecture for managing agents:

```python
from app.core.registry import agent_registry, AgentCapability

# List all agents
agents = agent_registry.list_agents()

# Find agents by capability
code_agents = agent_registry.find_by_capability(AgentCapability.CODE_GENERATION)

# Get agent metadata
metadata = agent_registry.get_metadata("reasoning_agent")
```

### Reasoning Module
The Thinking Engine provides structured reasoning capabilities:

```python
from app.core.reasoning import ThinkingEngine, ReasoningStrategy

engine = ThinkingEngine(default_strategy=ReasoningStrategy.CHAIN_OF_THOUGHT)

# Get reasoning-enhanced prompt
prompt = engine.get_reasoning_prompt("Solve this problem...")

# Create agent with reasoning
from app.core.agent import create_reasoning_agent

agent = create_reasoning_agent(
    name="solver",
    instruction="You solve complex problems",
    strategy="tree_of_thought"
)
```

### Available Reasoning Strategies
1. **Chain of Thought**: Step-by-step reasoning
2. **Tree of Thought**: Multiple approach evaluation
3. **Self-Reflection**: Self-critique and improvement
4. **Decomposition**: Break complex problems into parts
5. **Analogical**: Use analogies to guide thinking

## Microservice Principles

### 1. Stateless Design ✅
- No persistent state in service instances
- Sessions stored in external system (or in-memory for demo)
- Can scale horizontally without data loss
- Each request is independent

### 2. API-First ✅
- RESTful JSON API
- OpenAPI/Swagger documentation
- Versioned endpoints (v2.0)
- Standard HTTP methods

### 3. Self-Contained ✅
- Independent deployment unit
- Own dependencies (requirements.txt)
- No shared databases
- Explicit service contracts

### 4. Observable ✅
- **Metrics**: Prometheus endpoint at `/metrics`
- **Logging**: Structured JSON logs
- **Health**: `/health` endpoint with detailed status
- **Tracing**: Ready for OpenTelemetry integration

### 5. Resilient ✅
- Graceful degradation (mock mode)
- Error handling and retries
- Health checks for load balancers
- Circuit breaker ready

### 6. Secure ✅
- API key authentication
- Bearer token support  
- Rate limiting (60 req/min)
- CORS configuration
- Non-root Docker user

### 7. Discoverable ✅
- Service registration ready
- Kubernetes DNS
- Consul/Eureka compatible
- Health checks for discovery

### 8. Scalable ✅
- Horizontal scaling (stateless)
- Kubernetes HPA (2-10 pods)
- Load balancing ready
- Resource limits defined

### 9. Portable ✅
- Containerized (Docker)
- Cloud-agnostic
- Runs on: K8s, Cloud Run, ECS, VMs
- Environment-based config

### 10. Testable ✅
- Unit tests
- Integration tests (12 tests)
- Contract tests
- Health check tests

## Integration Capabilities

### As a Service
```python
# Other microservices call ADK service
import requests

response = requests.post(
    "http://adk-service:8080/agents/researcher/run",
    json={"input_text": "Query"}
)
```

### As a Library (Python SDK)
```python
# Import SDK into your application
from client import ADKClient

client = ADKClient("http://adk-service:8080")
response = client.run_agent("researcher", "Query")
```

### As a Sidecar
```yaml
# Run alongside your main container
containers:
  - name: main-app
    image: your-app
  - name: adk-sidecar
    image: adk-microservice
```

## Deployment Patterns

### Pattern 1: Standalone Service
```
Your App → ADK Service
```

### Pattern 2: Behind API Gateway
```
Client → API Gateway → ADK Service
```

### Pattern 3: Service Mesh
```
Service A ──┐
Service B ──┼→ Service Mesh → ADK Service
Service C ──┘
```

### Pattern 4: Event-Driven
```
Message Queue → ADK Service → Results Queue
```

## Service Contract

### Inputs (Request)
```json
{
  "input_text": "string",
  "context": {},
  "session_id": "uuid"
}
```

### Outputs (Response)
```json
{
  "agent_name": "string",
  "response": "string",
  "status": "success",
  "session_id": "uuid",
  "metadata": {}
}
```

## Configuration

All configuration via environment variables (12-factor app):

- **Service Config**: PORT, HOST, LOG_LEVEL
- **Google ADK**: GOOGLE_API_KEY, DEFAULT_MODEL
- **Security**: API_KEY, ALLOWED_ORIGINS
- **Performance**: MAX_REQUESTS_PER_MINUTE

## Monitoring

### Metrics Exposed
- `agent_requests_total` - Request count by agent & status
- `agent_request_duration_seconds` - Request latency
- `active_sessions` - Current session count
- `loaded_agents` - Agent count

### Health Check Response
```json
{
  "status": "healthy",
  "agents_loaded": 6,
  "uptime_seconds": 3600,
  "version": "2.0.0"
}
```

## Communication Protocols

1. **HTTP/REST** - Primary (port 8080)
2. **gRPC** - Future consideration
3. **WebSocket** - Future for streaming
4. **Message Queue** - Future for async

## Data Flow

```
1. Client Request → API Gateway
2. Authentication → Middleware
3. Rate Limiting → Middleware
4. Request Validation → Pydantic Models
5. Agent Execution → Core Service
6. Response Formatting → API Layer
7. Metrics Recording → Prometheus
8. Logging → Structured Logs
9. Response → Client
```

## Why This is a True Microservice

1. ✅ **Single Responsibility**: AI agent orchestration
2. ✅ **Independently Deployable**: No coupling to other services
3. ✅ **Business Capability**: Provides AI conversation capabilities
4. ✅ **Owns Its Data**: Manages its own sessions
5. ✅ **Technology Agnostic**: Works with any client/platform
6. ✅ **Failure Isolated**: Doesn't crash other services
7. ✅ **Autonomously Developed**: Can evolve independently
8. ✅ **Polyglot Friendly**: REST API works with any language

This ADK service can be **plugged into any architecture** as a reusable, independent component.
