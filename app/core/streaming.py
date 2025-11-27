"""
WebSocket Streaming Support.

This module provides real-time streaming responses via WebSocket
for agent interactions.
"""
from typing import Dict, Any, Optional, List, AsyncGenerator, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import asyncio
import json
import uuid
from collections import defaultdict

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class MessageType(Enum):
    """WebSocket message types."""
    # Client -> Server
    QUERY = "query"
    CANCEL = "cancel"
    PING = "ping"
    SUBSCRIBE = "subscribe"
    UNSUBSCRIBE = "unsubscribe"
    
    # Server -> Client
    RESPONSE = "response"
    STREAM_START = "stream_start"
    STREAM_CHUNK = "stream_chunk"
    STREAM_END = "stream_end"
    ERROR = "error"
    PONG = "pong"
    EVENT = "event"
    STATUS = "status"


@dataclass
class WSMessage:
    """WebSocket message structure."""
    type: MessageType
    payload: Dict[str, Any]
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    correlation_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value,
            "message_id": self.message_id,
            "correlation_id": self.correlation_id,
            "timestamp": self.timestamp.isoformat(),
            "payload": self.payload
        }
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WSMessage":
        return cls(
            type=MessageType(data["type"]),
            payload=data.get("payload", {}),
            message_id=data.get("message_id", str(uuid.uuid4())),
            correlation_id=data.get("correlation_id")
        )


@dataclass
class StreamContext:
    """Context for a streaming response."""
    stream_id: str
    agent_name: str
    query: str
    websocket: WebSocket
    started_at: datetime = field(default_factory=datetime.now)
    chunks_sent: int = 0
    cancelled: bool = False
    completed: bool = False
    
    async def send_chunk(self, content: str, metadata: Optional[Dict] = None) -> bool:
        """Send a stream chunk."""
        if self.cancelled or self.completed:
            return False
        
        try:
            message = WSMessage(
                type=MessageType.STREAM_CHUNK,
                payload={
                    "stream_id": self.stream_id,
                    "content": content,
                    "chunk_index": self.chunks_sent,
                    "metadata": metadata or {}
                },
                correlation_id=self.stream_id
            )
            await self.websocket.send_json(message.to_dict())
            self.chunks_sent += 1
            return True
        except Exception as e:
            logger.error(f"Failed to send chunk: {e}")
            return False
    
    async def complete(self, final_response: Optional[str] = None) -> None:
        """Complete the stream."""
        if self.completed:
            return
        
        self.completed = True
        message = WSMessage(
            type=MessageType.STREAM_END,
            payload={
                "stream_id": self.stream_id,
                "total_chunks": self.chunks_sent,
                "final_response": final_response,
                "duration_ms": (datetime.now() - self.started_at).total_seconds() * 1000
            },
            correlation_id=self.stream_id
        )
        
        try:
            await self.websocket.send_json(message.to_dict())
        except Exception as e:
            logger.error(f"Failed to send stream end: {e}")
    
    def cancel(self) -> None:
        """Cancel the stream."""
        self.cancelled = True


class ConnectionManager:
    """
    Manager for WebSocket connections.
    
    Handles connection lifecycle, broadcasting, and room management.
    """
    
    def __init__(self):
        self._connections: Dict[str, WebSocket] = {}
        self._user_connections: Dict[str, set] = defaultdict(set)
        self._subscriptions: Dict[str, set] = defaultdict(set)  # topic -> connection_ids
        self._active_streams: Dict[str, StreamContext] = {}
        self._lock = asyncio.Lock()
        
        logger.info("ConnectionManager initialized")
    
    async def connect(
        self,
        websocket: WebSocket,
        connection_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> str:
        """
        Accept and register a WebSocket connection.
        
        Returns:
            Connection ID
        """
        await websocket.accept()
        
        connection_id = connection_id or str(uuid.uuid4())
        
        async with self._lock:
            self._connections[connection_id] = websocket
            if user_id:
                self._user_connections[user_id].add(connection_id)
        
        logger.info(f"WebSocket connected: {connection_id}")
        
        # Send welcome message
        await self.send_message(
            connection_id,
            WSMessage(
                type=MessageType.STATUS,
                payload={
                    "status": "connected",
                    "connection_id": connection_id,
                    "server_time": datetime.now().isoformat()
                }
            )
        )
        
        return connection_id
    
    async def disconnect(self, connection_id: str) -> None:
        """Disconnect and cleanup a connection."""
        async with self._lock:
            # Remove from connections
            if connection_id in self._connections:
                del self._connections[connection_id]
            
            # Remove from user connections
            for user_id, conn_ids in self._user_connections.items():
                conn_ids.discard(connection_id)
            
            # Remove from subscriptions
            for topic, conn_ids in self._subscriptions.items():
                conn_ids.discard(connection_id)
            
            # Cancel active streams
            streams_to_cancel = [
                sid for sid, ctx in self._active_streams.items()
                if id(ctx.websocket) == id(self._connections.get(connection_id))
            ]
            for stream_id in streams_to_cancel:
                self._active_streams[stream_id].cancel()
                del self._active_streams[stream_id]
        
        logger.info(f"WebSocket disconnected: {connection_id}")
    
    async def send_message(
        self,
        connection_id: str,
        message: WSMessage
    ) -> bool:
        """Send a message to a specific connection."""
        websocket = self._connections.get(connection_id)
        if not websocket or websocket.client_state != WebSocketState.CONNECTED:
            return False
        
        try:
            await websocket.send_json(message.to_dict())
            return True
        except Exception as e:
            logger.error(f"Failed to send message to {connection_id}: {e}")
            return False
    
    async def broadcast(
        self,
        message: WSMessage,
        exclude: Optional[set] = None
    ) -> int:
        """
        Broadcast a message to all connections.
        
        Returns:
            Number of successful sends
        """
        exclude = exclude or set()
        sent = 0
        
        for conn_id in list(self._connections.keys()):
            if conn_id not in exclude:
                if await self.send_message(conn_id, message):
                    sent += 1
        
        return sent
    
    async def broadcast_to_topic(
        self,
        topic: str,
        message: WSMessage
    ) -> int:
        """
        Broadcast to all subscribers of a topic.
        
        Returns:
            Number of successful sends
        """
        sent = 0
        conn_ids = self._subscriptions.get(topic, set())
        
        for conn_id in list(conn_ids):
            if await self.send_message(conn_id, message):
                sent += 1
        
        return sent
    
    async def subscribe(self, connection_id: str, topic: str) -> None:
        """Subscribe a connection to a topic."""
        async with self._lock:
            self._subscriptions[topic].add(connection_id)
        logger.debug(f"Connection {connection_id} subscribed to {topic}")
    
    async def unsubscribe(self, connection_id: str, topic: str) -> None:
        """Unsubscribe a connection from a topic."""
        async with self._lock:
            self._subscriptions[topic].discard(connection_id)
        logger.debug(f"Connection {connection_id} unsubscribed from {topic}")
    
    def create_stream(
        self,
        websocket: WebSocket,
        agent_name: str,
        query: str
    ) -> StreamContext:
        """Create a new streaming context."""
        stream_id = str(uuid.uuid4())
        context = StreamContext(
            stream_id=stream_id,
            agent_name=agent_name,
            query=query,
            websocket=websocket
        )
        self._active_streams[stream_id] = context
        return context
    
    def get_stream(self, stream_id: str) -> Optional[StreamContext]:
        """Get an active stream context."""
        return self._active_streams.get(stream_id)
    
    def cancel_stream(self, stream_id: str) -> bool:
        """Cancel an active stream."""
        context = self._active_streams.get(stream_id)
        if context:
            context.cancel()
            return True
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get connection manager statistics."""
        return {
            "total_connections": len(self._connections),
            "users_connected": len(self._user_connections),
            "topics": len(self._subscriptions),
            "active_streams": len(self._active_streams)
        }


class StreamingAgent:
    """
    Wrapper for streaming agent responses.
    
    Converts agent output into WebSocket stream chunks.
    """
    
    def __init__(self, agent: Any, chunk_size: int = 50):
        self.agent = agent
        self.chunk_size = chunk_size
    
    async def stream_response(
        self,
        context: StreamContext,
        session_id: Optional[str] = None
    ) -> str:
        """
        Stream agent response to WebSocket.
        
        Returns:
            Complete response text
        """
        # Send stream start
        start_message = WSMessage(
            type=MessageType.STREAM_START,
            payload={
                "stream_id": context.stream_id,
                "agent": context.agent_name,
                "query": context.query
            },
            correlation_id=context.stream_id
        )
        await context.websocket.send_json(start_message.to_dict())
        
        full_response = ""
        
        try:
            # Check if agent supports streaming
            if hasattr(self.agent, 'stream'):
                async for chunk in self.agent.stream(context.query, session_id=session_id):
                    if context.cancelled:
                        break
                    
                    full_response += chunk
                    await context.send_chunk(chunk)
                    await asyncio.sleep(0)  # Yield control
            else:
                # Simulate streaming by chunking the response
                response = await self._run_agent(context.query, session_id)
                full_response = response
                
                # Send in chunks
                for i in range(0, len(response), self.chunk_size):
                    if context.cancelled:
                        break
                    
                    chunk = response[i:i + self.chunk_size]
                    await context.send_chunk(chunk)
                    await asyncio.sleep(0.01)  # Small delay for effect
            
            await context.complete(full_response)
            
        except Exception as e:
            error_message = WSMessage(
                type=MessageType.ERROR,
                payload={
                    "stream_id": context.stream_id,
                    "error": str(e),
                    "error_type": type(e).__name__
                },
                correlation_id=context.stream_id
            )
            await context.websocket.send_json(error_message.to_dict())
            raise
        
        return full_response
    
    async def _run_agent(self, query: str, session_id: Optional[str]) -> str:
        """Run the agent and get response."""
        if asyncio.iscoroutinefunction(self.agent.run):
            return await self.agent.run(query, session_id=session_id)
        else:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None, lambda: self.agent.run(query, session_id=session_id)
            )


async def websocket_handler(
    websocket: WebSocket,
    manager: ConnectionManager,
    agent_getter: Callable[[str], Any],
    connection_id: Optional[str] = None,
    user_id: Optional[str] = None
) -> None:
    """
    Generic WebSocket handler for agent interactions.
    
    Args:
        websocket: The WebSocket connection
        manager: Connection manager
        agent_getter: Function to get agent by name
        connection_id: Optional connection ID
        user_id: Optional user ID
    """
    conn_id = await manager.connect(websocket, connection_id, user_id)
    
    try:
        while True:
            try:
                data = await websocket.receive_json()
                message = WSMessage.from_dict(data)
                
                if message.type == MessageType.PING:
                    await manager.send_message(
                        conn_id,
                        WSMessage(type=MessageType.PONG, payload={})
                    )
                
                elif message.type == MessageType.QUERY:
                    agent_name = message.payload.get("agent", "default")
                    query = message.payload.get("query", "")
                    session_id = message.payload.get("session_id")
                    stream = message.payload.get("stream", True)
                    
                    agent = agent_getter(agent_name)
                    if not agent:
                        await manager.send_message(
                            conn_id,
                            WSMessage(
                                type=MessageType.ERROR,
                                payload={"error": f"Agent '{agent_name}' not found"},
                                correlation_id=message.message_id
                            )
                        )
                        continue
                    
                    if stream:
                        context = manager.create_stream(websocket, agent_name, query)
                        streaming_agent = StreamingAgent(agent)
                        asyncio.create_task(
                            streaming_agent.stream_response(context, session_id)
                        )
                    else:
                        # Non-streaming response
                        try:
                            if asyncio.iscoroutinefunction(agent.run):
                                response = await agent.run(query, session_id=session_id)
                            else:
                                response = agent.run(query, session_id=session_id)
                            
                            await manager.send_message(
                                conn_id,
                                WSMessage(
                                    type=MessageType.RESPONSE,
                                    payload={"response": response, "agent": agent_name},
                                    correlation_id=message.message_id
                                )
                            )
                        except Exception as e:
                            await manager.send_message(
                                conn_id,
                                WSMessage(
                                    type=MessageType.ERROR,
                                    payload={"error": str(e)},
                                    correlation_id=message.message_id
                                )
                            )
                
                elif message.type == MessageType.CANCEL:
                    stream_id = message.payload.get("stream_id")
                    if stream_id:
                        manager.cancel_stream(stream_id)
                
                elif message.type == MessageType.SUBSCRIBE:
                    topic = message.payload.get("topic")
                    if topic:
                        await manager.subscribe(conn_id, topic)
                
                elif message.type == MessageType.UNSUBSCRIBE:
                    topic = message.payload.get("topic")
                    if topic:
                        await manager.unsubscribe(conn_id, topic)
            
            except json.JSONDecodeError:
                await manager.send_message(
                    conn_id,
                    WSMessage(
                        type=MessageType.ERROR,
                        payload={"error": "Invalid JSON message"}
                    )
                )
    
    except WebSocketDisconnect:
        pass
    finally:
        await manager.disconnect(conn_id)


# Global connection manager
connection_manager = ConnectionManager()


def get_connection_manager() -> ConnectionManager:
    """Get the global connection manager."""
    return connection_manager
