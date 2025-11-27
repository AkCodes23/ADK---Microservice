"""
OpenTelemetry Integration for Distributed Tracing.

This module provides distributed tracing capabilities across agents
using OpenTelemetry standards.
"""
from typing import Dict, Any, Optional, Callable, TypeVar, ParamSpec
from dataclasses import dataclass, field
from functools import wraps
from datetime import datetime
from contextlib import contextmanager
import threading
import uuid
import time
import json

from app.utils.logger import setup_logger

logger = setup_logger(__name__)

# Type variables for decorators
P = ParamSpec('P')
T = TypeVar('T')


@dataclass
class SpanContext:
    """Context for a trace span."""
    trace_id: str
    span_id: str
    parent_span_id: Optional[str] = None
    baggage: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "baggage": self.baggage
        }


@dataclass
class Span:
    """
    A single span in a distributed trace.
    
    Represents a unit of work or operation.
    """
    name: str
    context: SpanContext
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    status: str = "OK"
    status_message: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: list = field(default_factory=list)
    kind: str = "INTERNAL"  # INTERNAL, SERVER, CLIENT, PRODUCER, CONSUMER
    
    def set_attribute(self, key: str, value: Any) -> None:
        """Set a span attribute."""
        self.attributes[key] = value
    
    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        """Add an event to the span."""
        self.events.append({
            "name": name,
            "timestamp": time.time(),
            "attributes": attributes or {}
        })
    
    def set_status(self, status: str, message: Optional[str] = None) -> None:
        """Set span status (OK, ERROR)."""
        self.status = status
        self.status_message = message
    
    def end(self) -> None:
        """End the span."""
        self.end_time = time.time()
    
    @property
    def duration_ms(self) -> Optional[float]:
        """Get span duration in milliseconds."""
        if self.end_time:
            return (self.end_time - self.start_time) * 1000
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.context.trace_id,
            "span_id": self.context.span_id,
            "parent_span_id": self.context.parent_span_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "status_message": self.status_message,
            "attributes": self.attributes,
            "events": self.events,
            "kind": self.kind
        }


class Tracer:
    """
    Tracer for creating and managing spans.
    
    Provides OpenTelemetry-compatible tracing without requiring
    the full OpenTelemetry SDK (can be used standalone or integrated).
    """
    
    def __init__(self, service_name: str = "adk-microservice"):
        self.service_name = service_name
        self._current_span: threading.local = threading.local()
        self._spans: Dict[str, Span] = {}
        self._completed_spans: list = []
        self._max_completed = 10000
        self._lock = threading.Lock()
        self._exporters: list = []
        
        logger.info(f"Tracer initialized for service: {service_name}")
    
    def _generate_id(self, length: int = 16) -> str:
        """Generate a random hex ID."""
        return uuid.uuid4().hex[:length]
    
    def get_current_span(self) -> Optional[Span]:
        """Get the current active span."""
        return getattr(self._current_span, 'span', None)
    
    def get_current_context(self) -> Optional[SpanContext]:
        """Get the current span context."""
        span = self.get_current_span()
        return span.context if span else None
    
    @contextmanager
    def start_span(
        self,
        name: str,
        kind: str = "INTERNAL",
        attributes: Optional[Dict[str, Any]] = None,
        parent_context: Optional[SpanContext] = None
    ):
        """
        Start a new span as a context manager.
        
        Usage:
            with tracer.start_span("operation") as span:
                span.set_attribute("key", "value")
                # do work
        """
        # Determine parent
        if parent_context:
            parent_span_id = parent_context.span_id
            trace_id = parent_context.trace_id
        elif current := self.get_current_span():
            parent_span_id = current.context.span_id
            trace_id = current.context.trace_id
        else:
            parent_span_id = None
            trace_id = self._generate_id(32)
        
        # Create span context
        context = SpanContext(
            trace_id=trace_id,
            span_id=self._generate_id(16),
            parent_span_id=parent_span_id
        )
        
        # Create span
        span = Span(
            name=name,
            context=context,
            kind=kind,
            attributes=attributes or {}
        )
        span.set_attribute("service.name", self.service_name)
        
        # Store and set as current
        with self._lock:
            self._spans[context.span_id] = span
        
        previous_span = getattr(self._current_span, 'span', None)
        self._current_span.span = span
        
        try:
            yield span
            span.set_status("OK")
        except Exception as e:
            span.set_status("ERROR", str(e))
            span.add_event("exception", {
                "exception.type": type(e).__name__,
                "exception.message": str(e)
            })
            raise
        finally:
            span.end()
            self._current_span.span = previous_span
            
            # Move to completed
            with self._lock:
                del self._spans[context.span_id]
                self._completed_spans.append(span)
                if len(self._completed_spans) > self._max_completed:
                    self._completed_spans = self._completed_spans[-self._max_completed:]
            
            # Export
            self._export_span(span)
    
    def start_active_span(
        self,
        name: str,
        **kwargs
    ) -> Span:
        """
        Start a span and return it (must manually end).
        
        Prefer using start_span() context manager instead.
        """
        parent_context = kwargs.pop('parent_context', None)
        
        if parent_context:
            parent_span_id = parent_context.span_id
            trace_id = parent_context.trace_id
        elif current := self.get_current_span():
            parent_span_id = current.context.span_id
            trace_id = current.context.trace_id
        else:
            parent_span_id = None
            trace_id = self._generate_id(32)
        
        context = SpanContext(
            trace_id=trace_id,
            span_id=self._generate_id(16),
            parent_span_id=parent_span_id
        )
        
        span = Span(name=name, context=context, **kwargs)
        span.set_attribute("service.name", self.service_name)
        
        with self._lock:
            self._spans[context.span_id] = span
        
        self._current_span.span = span
        return span
    
    def end_span(self, span: Span) -> None:
        """End a manually started span."""
        span.end()
        
        with self._lock:
            if span.context.span_id in self._spans:
                del self._spans[span.context.span_id]
            self._completed_spans.append(span)
        
        self._export_span(span)
    
    def add_exporter(self, exporter: Callable[[Span], None]) -> None:
        """Add a span exporter."""
        self._exporters.append(exporter)
    
    def _export_span(self, span: Span) -> None:
        """Export span to all registered exporters."""
        for exporter in self._exporters:
            try:
                exporter(span)
            except Exception as e:
                logger.error(f"Span export error: {e}")
    
    def get_trace(self, trace_id: str) -> list[Span]:
        """Get all spans for a trace ID."""
        return [
            s for s in self._completed_spans
            if s.context.trace_id == trace_id
        ]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get tracer statistics."""
        with self._lock:
            return {
                "service_name": self.service_name,
                "active_spans": len(self._spans),
                "completed_spans": len(self._completed_spans),
                "exporters": len(self._exporters)
            }


def trace(
    name: Optional[str] = None,
    kind: str = "INTERNAL",
    attributes: Optional[Dict[str, Any]] = None
):
    """
    Decorator for tracing functions.
    
    Usage:
        @trace("my_operation")
        def my_function():
            pass
    """
    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        span_name = name or func.__name__
        
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            with tracer.start_span(span_name, kind=kind, attributes=attributes) as span:
                span.set_attribute("function.name", func.__name__)
                span.set_attribute("function.module", func.__module__)
                return func(*args, **kwargs)
        
        @wraps(func)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            with tracer.start_span(span_name, kind=kind, attributes=attributes) as span:
                span.set_attribute("function.name", func.__name__)
                span.set_attribute("function.module", func.__module__)
                return await func(*args, **kwargs)
        
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return wrapper
    
    return decorator


class MetricsCollector:
    """
    Lightweight metrics collector for observability.
    
    Collects counters, gauges, and histograms.
    """
    
    def __init__(self, service_name: str = "adk-microservice"):
        self.service_name = service_name
        self._counters: Dict[str, int] = {}
        self._gauges: Dict[str, float] = {}
        self._histograms: Dict[str, list] = {}
        self._lock = threading.Lock()
        
        logger.info(f"MetricsCollector initialized for: {service_name}")
    
    def increment(self, name: str, value: int = 1, tags: Optional[Dict[str, str]] = None) -> None:
        """Increment a counter."""
        key = self._make_key(name, tags)
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + value
    
    def gauge(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Set a gauge value."""
        key = self._make_key(name, tags)
        with self._lock:
            self._gauges[key] = value
    
    def histogram(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Record a histogram value."""
        key = self._make_key(name, tags)
        with self._lock:
            if key not in self._histograms:
                self._histograms[key] = []
            self._histograms[key].append(value)
            # Keep last 1000 values
            if len(self._histograms[key]) > 1000:
                self._histograms[key] = self._histograms[key][-1000:]
    
    def _make_key(self, name: str, tags: Optional[Dict[str, str]]) -> str:
        """Create a key from name and tags."""
        if not tags:
            return name
        tag_str = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
        return f"{name}{{{tag_str}}}"
    
    def get_counter(self, name: str, tags: Optional[Dict[str, str]] = None) -> int:
        """Get a counter value."""
        key = self._make_key(name, tags)
        return self._counters.get(key, 0)
    
    def get_gauge(self, name: str, tags: Optional[Dict[str, str]] = None) -> Optional[float]:
        """Get a gauge value."""
        key = self._make_key(name, tags)
        return self._gauges.get(key)
    
    def get_histogram_stats(self, name: str, tags: Optional[Dict[str, str]] = None) -> Dict[str, float]:
        """Get histogram statistics."""
        key = self._make_key(name, tags)
        values = self._histograms.get(key, [])
        
        if not values:
            return {"count": 0}
        
        sorted_vals = sorted(values)
        count = len(sorted_vals)
        
        return {
            "count": count,
            "min": sorted_vals[0],
            "max": sorted_vals[-1],
            "mean": sum(sorted_vals) / count,
            "p50": sorted_vals[int(count * 0.5)],
            "p90": sorted_vals[int(count * 0.9)],
            "p99": sorted_vals[min(int(count * 0.99), count - 1)]
        }
    
    def get_all_metrics(self) -> Dict[str, Any]:
        """Get all metrics."""
        with self._lock:
            return {
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "histograms": {
                    k: self.get_histogram_stats(k) 
                    for k in self._histograms.keys()
                }
            }
    
    def reset(self) -> None:
        """Reset all metrics."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()


# Console exporter for development
def console_exporter(span: Span) -> None:
    """Export spans to console (for development)."""
    logger.debug(
        f"SPAN: {span.name} | "
        f"trace={span.context.trace_id[:8]} | "
        f"duration={span.duration_ms:.2f}ms | "
        f"status={span.status}"
    )


# JSON file exporter
class JSONFileExporter:
    """Export spans to a JSON file."""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self._lock = threading.Lock()
    
    def __call__(self, span: Span) -> None:
        with self._lock:
            with open(self.filepath, 'a') as f:
                f.write(json.dumps(span.to_dict()) + '\n')


# Global instances
tracer = Tracer()
metrics = MetricsCollector()


def get_tracer() -> Tracer:
    """Get the global tracer."""
    return tracer


def get_metrics() -> MetricsCollector:
    """Get the global metrics collector."""
    return metrics


# Agent-specific tracing utilities
class AgentTracer:
    """Specialized tracer for agent operations."""
    
    @staticmethod
    @contextmanager
    def trace_agent_request(agent_name: str, query: str):
        """Trace an agent request."""
        with tracer.start_span(
            f"agent.request.{agent_name}",
            kind="SERVER",
            attributes={
                "agent.name": agent_name,
                "agent.query_length": len(query)
            }
        ) as span:
            metrics.increment("agent.requests", tags={"agent": agent_name})
            start = time.time()
            try:
                yield span
                metrics.increment("agent.requests.success", tags={"agent": agent_name})
            except Exception:
                metrics.increment("agent.requests.error", tags={"agent": agent_name})
                raise
            finally:
                duration = (time.time() - start) * 1000
                metrics.histogram("agent.request.duration_ms", duration, tags={"agent": agent_name})
    
    @staticmethod
    @contextmanager
    def trace_llm_call(model: str, prompt_tokens: int = 0):
        """Trace an LLM API call."""
        with tracer.start_span(
            f"llm.call.{model}",
            kind="CLIENT",
            attributes={
                "llm.model": model,
                "llm.prompt_tokens": prompt_tokens
            }
        ) as span:
            metrics.increment("llm.calls", tags={"model": model})
            start = time.time()
            try:
                yield span
            finally:
                duration = (time.time() - start) * 1000
                metrics.histogram("llm.call.duration_ms", duration, tags={"model": model})
    
    @staticmethod
    @contextmanager
    def trace_tool_execution(tool_name: str):
        """Trace a tool execution."""
        with tracer.start_span(
            f"tool.execute.{tool_name}",
            kind="INTERNAL",
            attributes={"tool.name": tool_name}
        ) as span:
            metrics.increment("tool.executions", tags={"tool": tool_name})
            start = time.time()
            try:
                yield span
            except Exception:
                metrics.increment("tool.errors", tags={"tool": tool_name})
                raise
            finally:
                duration = (time.time() - start) * 1000
                metrics.histogram("tool.duration_ms", duration, tags={"tool": tool_name})
