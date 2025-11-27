"""
Event Bus for Agent-to-Agent Communication.

This module provides a pub/sub event system for inter-agent
communication and event-driven architecture.
"""
from typing import Dict, Any, Optional, List, Callable, Set, Awaitable, Union
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import asyncio
import threading
import uuid
from collections import defaultdict
import json

from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class EventPriority(Enum):
    """Event priority levels."""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class Event:
    """
    Event object for the event bus.
    
    Attributes:
        event_type: Type/name of the event
        payload: Event data
        source: Source of the event (agent name, service, etc.)
        priority: Event priority
        metadata: Additional metadata
    """
    event_type: str
    payload: Dict[str, Any]
    source: str
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    priority: EventPriority = EventPriority.NORMAL
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    correlation_id: Optional[str] = None
    reply_to: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "payload": self.payload,
            "source": self.source,
            "priority": self.priority.value,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "correlation_id": self.correlation_id,
            "reply_to": self.reply_to
        }
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Event":
        return cls(
            event_id=data.get("event_id", str(uuid.uuid4())),
            event_type=data["event_type"],
            payload=data["payload"],
            source=data["source"],
            priority=EventPriority(data.get("priority", 1)),
            timestamp=datetime.fromisoformat(data["timestamp"]) if "timestamp" in data else datetime.now(),
            metadata=data.get("metadata", {}),
            correlation_id=data.get("correlation_id"),
            reply_to=data.get("reply_to")
        )


# Type aliases for handlers
SyncHandler = Callable[[Event], None]
AsyncHandler = Callable[[Event], Awaitable[None]]
Handler = Union[SyncHandler, AsyncHandler]


@dataclass
class Subscription:
    """Subscription to an event type."""
    subscriber_id: str
    event_type: str  # Can be pattern like "agent.*"
    handler: Handler
    is_async: bool
    filter_func: Optional[Callable[[Event], bool]] = None
    priority: EventPriority = EventPriority.NORMAL
    created_at: datetime = field(default_factory=datetime.now)


class EventBus:
    """
    Central event bus for publish/subscribe messaging.
    
    Features:
    - Sync and async handlers
    - Event filtering
    - Pattern-based subscriptions (wildcards)
    - Priority-based delivery
    - Event history
    - Dead letter queue
    """
    
    def __init__(
        self,
        max_history: int = 1000,
        enable_dead_letter: bool = True
    ):
        self._subscriptions: Dict[str, List[Subscription]] = defaultdict(list)
        self._pattern_subscriptions: List[Subscription] = []
        self._lock = threading.RLock()
        self._event_history: List[Event] = []
        self._max_history = max_history
        self._dead_letter_queue: List[tuple[Event, str]] = []
        self._enable_dead_letter = enable_dead_letter
        
        # Statistics
        self._events_published = 0
        self._events_delivered = 0
        self._events_failed = 0
        
        logger.info("EventBus initialized")
    
    def subscribe(
        self,
        event_type: str,
        handler: Handler,
        subscriber_id: Optional[str] = None,
        filter_func: Optional[Callable[[Event], bool]] = None,
        priority: EventPriority = EventPriority.NORMAL
    ) -> str:
        """
        Subscribe to an event type.
        
        Args:
            event_type: Event type to subscribe to (supports wildcards: "agent.*")
            handler: Handler function (sync or async)
            subscriber_id: Unique subscriber ID (auto-generated if not provided)
            filter_func: Optional filter function
            priority: Subscription priority
            
        Returns:
            Subscriber ID
        """
        subscriber_id = subscriber_id or str(uuid.uuid4())
        is_async = asyncio.iscoroutinefunction(handler)
        
        subscription = Subscription(
            subscriber_id=subscriber_id,
            event_type=event_type,
            handler=handler,
            is_async=is_async,
            filter_func=filter_func,
            priority=priority
        )
        
        with self._lock:
            if "*" in event_type:
                self._pattern_subscriptions.append(subscription)
            else:
                self._subscriptions[event_type].append(subscription)
        
        logger.debug(f"Subscribed '{subscriber_id}' to '{event_type}'")
        return subscriber_id
    
    def unsubscribe(self, subscriber_id: str) -> bool:
        """
        Unsubscribe a subscriber.
        
        Args:
            subscriber_id: The subscriber ID to remove
            
        Returns:
            True if unsubscribed, False if not found
        """
        with self._lock:
            # Check exact subscriptions
            for event_type, subs in self._subscriptions.items():
                for sub in subs:
                    if sub.subscriber_id == subscriber_id:
                        subs.remove(sub)
                        logger.debug(f"Unsubscribed '{subscriber_id}' from '{event_type}'")
                        return True
            
            # Check pattern subscriptions
            for sub in self._pattern_subscriptions:
                if sub.subscriber_id == subscriber_id:
                    self._pattern_subscriptions.remove(sub)
                    logger.debug(f"Unsubscribed '{subscriber_id}' from pattern")
                    return True
        
        return False
    
    def publish(self, event: Event) -> int:
        """
        Publish an event synchronously.
        
        Args:
            event: The event to publish
            
        Returns:
            Number of handlers that received the event
        """
        self._events_published += 1
        self._add_to_history(event)
        
        handlers = self._get_handlers(event)
        delivered = 0
        
        for subscription in handlers:
            try:
                if subscription.is_async:
                    # Run async handler in event loop
                    try:
                        loop = asyncio.get_event_loop()
                        if loop.is_running():
                            asyncio.create_task(subscription.handler(event))
                        else:
                            loop.run_until_complete(subscription.handler(event))
                    except RuntimeError:
                        # No event loop, create one
                        asyncio.run(subscription.handler(event))
                else:
                    subscription.handler(event)
                
                delivered += 1
                self._events_delivered += 1
                
            except Exception as e:
                self._events_failed += 1
                logger.error(
                    f"Handler error for event '{event.event_type}': {e}"
                )
                if self._enable_dead_letter:
                    self._dead_letter_queue.append((event, str(e)))
        
        return delivered
    
    async def publish_async(self, event: Event) -> int:
        """
        Publish an event asynchronously.
        
        Args:
            event: The event to publish
            
        Returns:
            Number of handlers that received the event
        """
        self._events_published += 1
        self._add_to_history(event)
        
        handlers = self._get_handlers(event)
        delivered = 0
        
        tasks = []
        sync_handlers = []
        
        for subscription in handlers:
            if subscription.is_async:
                tasks.append(subscription.handler(event))
            else:
                sync_handlers.append(subscription)
        
        # Execute async handlers
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    self._events_failed += 1
                    logger.error(f"Async handler error: {result}")
                    if self._enable_dead_letter:
                        self._dead_letter_queue.append((event, str(result)))
                else:
                    delivered += 1
                    self._events_delivered += 1
        
        # Execute sync handlers
        for subscription in sync_handlers:
            try:
                subscription.handler(event)
                delivered += 1
                self._events_delivered += 1
            except Exception as e:
                self._events_failed += 1
                logger.error(f"Sync handler error: {e}")
                if self._enable_dead_letter:
                    self._dead_letter_queue.append((event, str(e)))
        
        return delivered
    
    def _get_handlers(self, event: Event) -> List[Subscription]:
        """Get all handlers for an event, sorted by priority."""
        handlers = []
        
        with self._lock:
            # Get exact match subscriptions
            handlers.extend(self._subscriptions.get(event.event_type, []))
            
            # Get pattern match subscriptions
            for sub in self._pattern_subscriptions:
                if self._matches_pattern(event.event_type, sub.event_type):
                    handlers.append(sub)
        
        # Filter and sort by priority
        handlers = [
            h for h in handlers
            if h.filter_func is None or h.filter_func(event)
        ]
        handlers.sort(key=lambda h: h.priority.value, reverse=True)
        
        return handlers
    
    def _matches_pattern(self, event_type: str, pattern: str) -> bool:
        """Check if event type matches a pattern with wildcards."""
        if pattern == "*":
            return True
        
        pattern_parts = pattern.split(".")
        event_parts = event_type.split(".")
        
        for i, part in enumerate(pattern_parts):
            if part == "*":
                continue
            if part == "**":
                return True  # Match remaining
            if i >= len(event_parts) or event_parts[i] != part:
                return False
        
        return len(pattern_parts) == len(event_parts)
    
    def _add_to_history(self, event: Event) -> None:
        """Add event to history, maintaining max size."""
        self._event_history.append(event)
        if len(self._event_history) > self._max_history:
            self._event_history = self._event_history[-self._max_history:]
    
    def get_history(
        self,
        event_type: Optional[str] = None,
        limit: int = 100
    ) -> List[Event]:
        """Get event history, optionally filtered by type."""
        events = self._event_history
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        return events[-limit:]
    
    def get_dead_letters(self, limit: int = 100) -> List[tuple[Event, str]]:
        """Get dead letter queue contents."""
        return self._dead_letter_queue[-limit:]
    
    def clear_dead_letters(self) -> int:
        """Clear the dead letter queue."""
        count = len(self._dead_letter_queue)
        self._dead_letter_queue.clear()
        return count
    
    def get_stats(self) -> Dict[str, Any]:
        """Get event bus statistics."""
        with self._lock:
            total_subscriptions = sum(len(s) for s in self._subscriptions.values())
            total_subscriptions += len(self._pattern_subscriptions)
            
            return {
                "total_subscriptions": total_subscriptions,
                "event_types": list(self._subscriptions.keys()),
                "pattern_subscriptions": len(self._pattern_subscriptions),
                "events_published": self._events_published,
                "events_delivered": self._events_delivered,
                "events_failed": self._events_failed,
                "history_size": len(self._event_history),
                "dead_letter_size": len(self._dead_letter_queue)
            }


# Predefined event types for the agent system
class AgentEvents:
    """Standard event types for agents."""
    AGENT_STARTED = "agent.started"
    AGENT_STOPPED = "agent.stopped"
    AGENT_ERROR = "agent.error"
    AGENT_REQUEST = "agent.request"
    AGENT_RESPONSE = "agent.response"
    AGENT_DELEGATED = "agent.delegated"
    
    MEMORY_STORED = "memory.stored"
    MEMORY_RETRIEVED = "memory.retrieved"
    MEMORY_CLEARED = "memory.cleared"
    
    SESSION_CREATED = "session.created"
    SESSION_ENDED = "session.ended"
    
    REASONING_STARTED = "reasoning.started"
    REASONING_STEP = "reasoning.step"
    REASONING_COMPLETED = "reasoning.completed"


# Global event bus instance
event_bus = EventBus()


def get_event_bus() -> EventBus:
    """Get the global event bus."""
    return event_bus


def emit(
    event_type: str,
    payload: Dict[str, Any],
    source: str,
    **kwargs
) -> int:
    """
    Convenience function to emit an event.
    
    Args:
        event_type: Type of event
        payload: Event data
        source: Event source
        **kwargs: Additional event attributes
        
    Returns:
        Number of handlers that received the event
    """
    event = Event(
        event_type=event_type,
        payload=payload,
        source=source,
        **kwargs
    )
    return event_bus.publish(event)


async def emit_async(
    event_type: str,
    payload: Dict[str, Any],
    source: str,
    **kwargs
) -> int:
    """Async version of emit."""
    event = Event(
        event_type=event_type,
        payload=payload,
        source=source,
        **kwargs
    )
    return await event_bus.publish_async(event)
