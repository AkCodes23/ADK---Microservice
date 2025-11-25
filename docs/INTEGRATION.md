# Integration Guide

## Overview

The ADK Microservice is designed as a **true microservice** that can be integrated anywhere. This guide shows you how to connect it to your applications.

## Architecture Principles

This service follows microservice best practices:

✅ **Stateless Design** - Can scale horizontally  
✅ **API-First** - RESTful JSON API  
✅ **Self-Contained** - Independent deployment  
✅ **Containerized** - Docker/Kubernetes ready  
✅ **Observable** - Metrics, logs, health checks  
✅ **Secure** - Authentication & rate limiting  

## Integration Methods

### 1. Python SDK (Recommended)

Use the provided Python client library for seamless integration:

```python
from client import ADKClient

# Connect to your ADK service
client = ADKClient("http://your-adk-service:8080", api_key="your-key")

# Use agents
response = client.run_agent("researcher", "What is AI?")
print(response.response)
```

**Install:**
```bash
# Add the client directory to your Python path
# Or copy client/ folder to your project
```

### 2. Direct HTTP/REST API

Call the service using any HTTP client:

```bash
# List agents
curl http://your-adk-service:8080/agents

# Run an agent
curl -X POST http://your-adk-service:8080/agents/researcher/run \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-key" \
  -d '{"input_text": "Hello"}'
```

### 3. Service-to-Service (Microservices)

**Docker Compose:**
```yaml
version: '3.8'
services:
  adk-service:
    image: adk-microservice:latest
    environment:
      - GOOGLE_API_KEY=${GOOGLE_API_KEY}
    ports:
      - "8080:8080"
  
  your-service:
    image: your-app:latest
    environment:
      - ADK_SERVICE_URL=http://adk-service:8080
    depends_on:
      - adk-service
```

**Kubernetes:**
```yaml
# Service discovery via Kubernetes DNS
apiVersion: v1
kind: Service
metadata:
  name: adk-service
spec:
  selector:
    app: adk-microservice
  ports:
    - port: 80
      targetPort: 8080
```

Then in your app: `http://adk-service.default.svc.cluster.local`

## Integration Patterns

### Pattern 1: Simple Q&A

```python
from client import ask_agent

answer = ask_agent("researcher", "What is quantum computing?")
```

### Pattern 2: Conversational Agent

```python
from client import ADKClient, ADKConversation

client = ADKClient("http://adk-service:8080")
conv = ADKConversation(client, "researcher")

conv.send("What is Python?")
conv.send("Tell me more")
conv.end()
```

### Pattern 3: Web Application Integration

**Flask:**
```python
from flask import Flask, request
from client import ADKClient

app = Flask(__name__)
adk = ADKClient("http://adk-service:8080")

@app.route('/ask', methods=['POST'])
def ask():
    question = request.json['question']
    response = adk.run_agent("researcher", question)
    return {'answer': response.response}
```

**FastAPI:**
```python
from fastapi import FastAPI
from client import ADKClient

app = FastAPI()
adk = ADKClient("http://adk-service:8080")

@app.post("/ask")
async def ask(question: str):
    response = adk.run_agent("researcher", question)
    return {"answer": response.response}
```

### Pattern 4: Background Job Processing

```python
from celery import Celery
from client import ADKClient

celery = Celery('tasks')
adk = ADKClient("http://adk-service:8080")

@celery.task
def process_with_adk(input_text):
    response = adk.run_agent("researcher", input_text)
    return response.response
```

## Authentication

Enable API key authentication:

```bash
# Set in .env
API_KEY=your-secret-key-here
```

Then use in requests:
```python
# Python SDK
client = ADKClient("http://adk-service:8080", api_key="your-key")

# HTTP
curl -H "X-API-Key: your-key" http://adk-service:8080/agents
```

## Rate Limiting

Default: 60 requests/minute per IP. Configure in environment:

```bash
MAX_REQUESTS_PER_MINUTE=100
```

## Service Discovery

### Consul Registration

```python
import consul

c = consul.Consul()
c.agent.service.register(
    'adk-service',
    service_id='adk-1',
    address='10.0.0.1',
    port=8080,
    check=consul.Check.http('http://10.0.0.1:8080/health', '10s')
)
```

### Kubernetes

Service is auto-discoverable via DNS:
- Same namespace: `http://adk-service`
- Cross-namespace: `http://adk-service.namespace.svc.cluster.local`

## Monitoring Integration

### Prometheus

Add to `prometheus.yml`:
```yaml
scrape_configs:
  - job_name: 'adk-service'
    static_configs:
      - targets: ['adk-service:8080']
    metrics_path: '/metrics'
```

### Health Checks

```bash
# Kubernetes liveness/readiness
livenessProbe:
  httpGet:
    path: /health
    port: 8080

# Docker healthcheck
HEALTHCHECK CMD curl -f http://localhost:8080/health || exit 1
```

## Environment Variables

Key configuration options:

```bash
# Google ADK
GOOGLE_API_KEY=your-api-key
DEFAULT_MODEL=gemini-2.0-flash-exp

# Service Configuration
API_HOST=0.0.0.0
API_PORT=8080
LOG_LEVEL=INFO

# Security
API_KEY=your-api-key              # Optional authentication
ALLOWED_ORIGINS=*                  # CORS configuration

# Performance
MAX_REQUESTS_PER_MINUTE=60
MAX_SESSION_AGE_HOURS=24
```

## Examples

See `/examples/integration_examples.py` for complete examples including:

1. Simple Q&A
2. Multi-turn conversations
3. Flask integration
4. FastAPI integration
5. Batch processing
6. Service-to-service communication
7. Error handling
8. Async processing

## Best Practices

1. **Use the Python SDK** for type safety and convenience
2. **Enable authentication** in production
3. **Set rate limits** appropriate for your use case
4. **Monitor with Prometheus** for production observability
5. **Use sessions** for conversational interfaces
6. **Handle errors** gracefully with retries
7. **Load balance** for high availability

## Support

- API Documentation: `http://your-service:8080/docs`
- Health Check: `http://your-service:8080/health`
- Metrics: `http://your-service:8080/metrics`
