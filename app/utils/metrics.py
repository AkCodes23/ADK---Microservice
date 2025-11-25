from prometheus_client import Counter, Histogram, Gauge, generate_latest
from prometheus_client import CONTENT_TYPE_LATEST
from fastapi import Response
import time

# Define metrics
agent_requests_total = Counter(
    'agent_requests_total',
    'Total number of agent requests',
    ['agent_name', 'status']
)

agent_request_duration = Histogram(
    'agent_request_duration_seconds',
    'Time spent processing agent requests',
    ['agent_name']
)

active_sessions = Gauge(
    'active_sessions',
    'Number of active conversation sessions'
)

loaded_agents = Gauge(
    'loaded_agents',
    'Number of loaded agents'
)


class MetricsMiddleware:
    """Middleware to track metrics."""
    
    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - self.start_time
        agent_request_duration.labels(agent_name=self.agent_name).observe(duration)
        
        status = 'error' if exc_type else 'success'
        agent_requests_total.labels(agent_name=self.agent_name, status=status).inc()


def get_metrics():
    """Generate Prometheus metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
