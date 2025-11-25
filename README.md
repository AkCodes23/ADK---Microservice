# Google ADK Microservice

![Version](https://img.shields.io/badge/version-2.0.0-blue)
![Python](https://img.shields.io/badge/Python-3.11+-green)
![FastAPI](https://img.shields.io/badge/FastAPI-Production-teal)
![Architecture](https://img.shields.io/badge/Architecture-Microservice-orange)

**A production-ready, true microservice for Google Agent Development Kit (ADK)**  
**Connect it anywhere • Use our SDK • Deploy everywhere**

- Python 3.11+
- Docker (optional)
- Google API Key (optional for mock mode)

## 🛠️ Installation

### Option 1: Local Setup

1. **Clone the repository**
   ```bash
   # Edit .env and add your GOOGLE_API_KEY
   ```

4. **Run the service**
   ```bash
   uvicorn app.main:app --reload --port 8080
   ```

### Option 2: Docker

1. **Build the image**
   ```bash
   docker build -t adk-service .
   ```

2. **Run with Docker Compose**
   ```bash
   docker-compose up
   ```

The service will be available at `http://localhost:8080`

## 📚 API Documentation

### Available Endpoints

#### `GET /`
Get service information and status.

**Response:**
```json
{
  "service": "Google ADK Microservice",
  "version": "1.0.0",
  "status": "running",
  "agents": 4
}
```

#### `GET /health`
Health check endpoint.

#### `GET /agents`
List all available agents.

**Response:**
```json
{
  "agents": ["research", "code_assistant", "data_analyst"]
}
```

#### `POST /agents/{agent_name}/run`
Execute a specific agent.

**Request Body:**
```json
{
  "input_text": "What is quantum computing?",
  "context": {}
}
```

**Response:**
```json
{
  "agent_name": "research",
  "response": "Quantum computing is...",
  "status": "success"
}
```

```

## 🔧 Creating Custom Agents

1. Create a new file in `app/agents/` (e.g., `my_agent.py`)
2. Define your agent:

```python
from app.core.agent import ADKAgent
from app.tools.calculator_tool import calculator

agent = ADKAgent(
    name="my_custom_agent",
    system_instruction="You are a helpful assistant that..."
)

agent.add_tool(calculator)
```

3. Restart the service - your agent will be automatically loaded!

## 🛠️ Creating Custom Tools

1. Create a tool file in `app/tools/` (e.g., `my_tool.py`)
2. Use the `@tool` decorator:

```python
from app.core.tools import tool

@tool(name="my_tool")
def my_tool(param: str) -> str:
    """Tool description."""
    return f"Processed: {param}"
```

3. Import and add to your agent:

```python
from app.tools.my_tool import my_tool
agent.add_tool(my_tool)
```

## 🎯 Google ADK API Patterns

This microservice follows the official Google ADK API patterns:

### Single Agent with Tools
```python
from app.core.agent import ADKAgent

agent = ADKAgent(
    name="search_assistant",
    model="gemini-2.0-flash-exp",
    instruction="You are a helpful assistant.",
    description="An assistant that can search the web.",
    tools=[google_search]  # Uses google.adk.tools.google_search
)
```

### Multi-Agent Coordinator
```python
# Create sub-agents
greeter = ADKAgent(name="greeter", ...)
task_executor = ADKAgent(name="task_executor", ...)

# Create coordinator with sub-agents
coordinator = ADKAgent(
    name="coordinator",
    model="gemini-2.0-flash-exp",
    sub_agents=[greeter, task_executor]
)
```

**See [ADK_PATTERNS.md](file:///a:/Projects/ADK/docs/ADK_PATTERNS.md) for detailed examples.**

## ⚙️ Configuration

Environment variables (`.env` file):

```env
GOOGLE_API_KEY=your_api_key_here
GOOGLE_PROJECT_ID=your_project_id
DEFAULT_MODEL=gemini-2.0-flash-exp
API_HOST=0.0.0.0
API_PORT=8080
LOG_LEVEL=INFO
```

## 🧪 Testing

Run tests with pytest:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app tests/

# Run specific test
pytest tests/test_agent.py
```

## 🚢 Deployment

### Cloud Run (Google Cloud)
```bash
gcloud run deploy adk-service \
  --source . \
  --region us-central1 \
  --allow-unauthenticated
```

### Kubernetes
```bash
kubectl apply -f k8s/deployment.yaml
```

### Docker Swarm
```bash
docker stack deploy -c docker-compose.yml adk
```

## 📁 Project Structure

```
ADK/
├── app/
│   ├── agents/          # Agent implementations
│   ├── core/            # Core ADK wrapper classes
│   ├── tools/           # Tool implementations
│   ├── utils/           # Utilities (logging, etc.)
│   ├── config.py        # Configuration
│   └── main.py          # FastAPI app
├── tests/               # Unit tests
├── .env.example         # Environment template
├── Dockerfile           # Container definition
├── docker-compose.yml   # Multi-container setup
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

MIT License - feel free to use this in your projects!

## 🔗 Resources

- [Google ADK Documentation](https://google.github.io/adk-docs/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [ADK Python Package](https://pypi.org/project/google-adk/)

## 💡 Examples

See the `tests/test_api.py` file for more usage examples.

## 🐛 Troubleshooting

**Service won't start:**
- Check Python version (3.11+ required)
- Verify all dependencies are installed
- Check logs for specific errors

**Mock mode activated:**
- Set `GOOGLE_API_KEY` in `.env` file
- Ensure API key is valid and has necessary permissions

**Agent not loading:**
- Check agent file ends with `_agent.py`
- Verify `agent` variable is exported from module
- Check logs for import errors

