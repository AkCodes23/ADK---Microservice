# API Documentation

## Overview
The Google ADK Microservice provides a REST API for interacting with AI agents built on the Google Agent Development Kit.

## Base URL
```
http://localhost:8080
```

## Authentication
Currently, the API is open (no authentication required). For production deployments, consider adding API key authentication or OAuth.

## Endpoints

### 1. Get Service Information
```http
GET /
```

**Response:**
```json
{
  "service": "Google ADK Microservice",
  "version": "1.0.0",
  "status": "running",
  "agents": 4
}
```

### 2. Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "agents_loaded": 4
}
```

### 3. List Agents
```http
GET /agents
```

**Response:**
```json
{
  "agents": [
    "research",
    "code_assistant",
    "data_analyst"
  ]
}
```

### 4. Run Agent
```http
POST /agents/{agent_name}/run
```

**Path Parameters:**
- `agent_name` (string, required): Name of the agent to execute

**Request Body:**
```json
{
  "input_text": "Your prompt here",
  "context": {}
}
```

**Request Body Schema:**
- `input_text` (string, required): The prompt/question for the agent
- `context` (object, optional): Additional context for the agent

**Response:**
```json
{
  "agent_name": "research",
  "response": "Agent's response text...",
  "status": "success"
}
```

**Error Responses:**

404 Not Found:
```json
{
  "detail": "Agent 'unknown_agent' not found"
}
```

500 Internal Server Error:
```json
{
  "detail": "Error executing agent 'research': ..."
}
```

## Usage Examples

### Python
```python
import requests

url = "http://localhost:8080/agents/research/run"
payload = {
    "input_text": "What is machine learning?",
    "context": {}
}

response = requests.post(url, json=payload)
print(response.json())
```

### JavaScript (Node.js)
```javascript
const axios = require('axios');

const url = 'http://localhost:8080/agents/research/run';
const data = {
    input_text: 'What is machine learning?',
    context: {}
};

axios.post(url, data)
    .then(response => console.log(response.data))
    .catch(error => console.error(error));
```

### cURL
```bash
curl -X POST "http://localhost:8080/agents/research/run" \
  -H "Content-Type: application/json" \
  -d '{"input_text": "What is machine learning?"}'
```

## Rate Limiting
Currently, there are no rate limits. For production use, implement rate limiting using middleware.

## CORS
CORS is enabled for all origins. Modify `app/main.py` to restrict origins in production.

## Interactive Documentation
Visit these URLs when the service is running:
- Swagger UI: `http://localhost:8080/docs`
- ReDoc: `http://localhost:8080/redoc`
