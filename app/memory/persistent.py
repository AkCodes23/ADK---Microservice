"""
Persistent Conversation History.

This module provides persistent storage for conversation history
using SQLite (with PostgreSQL support as an extension).
"""
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import sqlite3
import threading
from pathlib import Path
from contextlib import contextmanager

from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class MessageRole(Enum):
    """Message role types."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


@dataclass
class Message:
    """A single message in a conversation."""
    id: Optional[int] = None
    conversation_id: str = ""
    role: MessageRole = MessageRole.USER
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    tokens: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "role": self.role.value,
            "content": self.content,
            "metadata": self.metadata,
            "tokens": self.tokens,
            "created_at": self.created_at.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Message':
        return cls(
            id=data.get("id"),
            conversation_id=data.get("conversation_id", ""),
            role=MessageRole(data.get("role", "user")),
            content=data.get("content", ""),
            metadata=data.get("metadata", {}),
            tokens=data.get("tokens", 0),
            created_at=datetime.fromisoformat(data["created_at"]) 
                if data.get("created_at") else datetime.now()
        )


@dataclass
class Conversation:
    """A conversation with multiple messages."""
    id: str
    user_id: Optional[str] = None
    agent_name: str = ""
    title: Optional[str] = None
    summary: Optional[str] = None
    messages: List[Message] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    @property
    def message_count(self) -> int:
        return len(self.messages)
    
    @property
    def total_tokens(self) -> int:
        return sum(m.tokens for m in self.messages)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "agent_name": self.agent_name,
            "title": self.title,
            "summary": self.summary,
            "message_count": self.message_count,
            "total_tokens": self.total_tokens,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }


class ConversationStore:
    """
    SQLite-based persistent conversation store.
    
    Features:
    - CRUD operations for conversations and messages
    - Full-text search
    - Pagination and filtering
    - Thread-safe operations
    """
    
    def __init__(self, db_path: str = "conversations.db"):
        self.db_path = db_path
        self._local = threading.local()
        self._init_db()
        
        logger.info(f"ConversationStore initialized with {db_path}")
    
    @contextmanager
    def _get_connection(self):
        """Get a thread-local database connection."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                self.db_path,
                detect_types=sqlite3.PARSE_DECLTYPES
            )
            self._local.conn.row_factory = sqlite3.Row
        
        try:
            yield self._local.conn
        except Exception as e:
            self._local.conn.rollback()
            raise
    
    def _init_db(self) -> None:
        """Initialize database schema."""
        with self._get_connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    agent_name TEXT NOT NULL,
                    title TEXT,
                    summary TEXT,
                    metadata TEXT DEFAULT '{}',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}',
                    tokens INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
                        ON DELETE CASCADE
                );
                
                CREATE INDEX IF NOT EXISTS idx_conversations_user 
                    ON conversations(user_id);
                CREATE INDEX IF NOT EXISTS idx_conversations_agent 
                    ON conversations(agent_name);
                CREATE INDEX IF NOT EXISTS idx_messages_conversation 
                    ON messages(conversation_id);
                CREATE INDEX IF NOT EXISTS idx_messages_created 
                    ON messages(created_at);
                
                -- Full-text search table
                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    content,
                    conversation_id,
                    content='messages',
                    content_rowid='id'
                );
                
                -- Triggers to keep FTS in sync
                CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
                    INSERT INTO messages_fts(rowid, content, conversation_id)
                    VALUES (new.id, new.content, new.conversation_id);
                END;
                
                CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
                    INSERT INTO messages_fts(messages_fts, rowid, content, conversation_id)
                    VALUES ('delete', old.id, old.content, old.conversation_id);
                END;
                
                CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
                    INSERT INTO messages_fts(messages_fts, rowid, content, conversation_id)
                    VALUES ('delete', old.id, old.content, old.conversation_id);
                    INSERT INTO messages_fts(rowid, content, conversation_id)
                    VALUES (new.id, new.content, new.conversation_id);
                END;
            """)
            conn.commit()
    
    # Conversation CRUD
    
    def create_conversation(
        self,
        conversation_id: str,
        agent_name: str,
        user_id: Optional[str] = None,
        title: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Conversation:
        """Create a new conversation."""
        with self._get_connection() as conn:
            conn.execute(
                """INSERT INTO conversations 
                   (id, user_id, agent_name, title, metadata)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    conversation_id,
                    user_id,
                    agent_name,
                    title,
                    json.dumps(metadata or {})
                )
            )
            conn.commit()
        
        logger.debug(f"Created conversation {conversation_id}")
        return Conversation(
            id=conversation_id,
            user_id=user_id,
            agent_name=agent_name,
            title=title,
            metadata=metadata or {}
        )
    
    def get_conversation(
        self,
        conversation_id: str,
        include_messages: bool = True
    ) -> Optional[Conversation]:
        """Get a conversation by ID."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?",
                (conversation_id,)
            ).fetchone()
            
            if not row:
                return None
            
            conversation = Conversation(
                id=row["id"],
                user_id=row["user_id"],
                agent_name=row["agent_name"],
                title=row["title"],
                summary=row["summary"],
                metadata=json.loads(row["metadata"] or "{}"),
                created_at=row["created_at"],
                updated_at=row["updated_at"]
            )
            
            if include_messages:
                messages = conn.execute(
                    """SELECT * FROM messages 
                       WHERE conversation_id = ? 
                       ORDER BY created_at""",
                    (conversation_id,)
                ).fetchall()
                
                conversation.messages = [
                    Message(
                        id=m["id"],
                        conversation_id=m["conversation_id"],
                        role=MessageRole(m["role"]),
                        content=m["content"],
                        metadata=json.loads(m["metadata"] or "{}"),
                        tokens=m["tokens"],
                        created_at=m["created_at"]
                    )
                    for m in messages
                ]
            
            return conversation
    
    def list_conversations(
        self,
        user_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        limit: int = 50,
        offset: int = 0
    ) -> List[Conversation]:
        """List conversations with optional filtering."""
        with self._get_connection() as conn:
            query = "SELECT * FROM conversations WHERE 1=1"
            params = []
            
            if user_id:
                query += " AND user_id = ?"
                params.append(user_id)
            if agent_name:
                query += " AND agent_name = ?"
                params.append(agent_name)
            
            query += " ORDER BY updated_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])
            
            rows = conn.execute(query, params).fetchall()
            
            return [
                Conversation(
                    id=r["id"],
                    user_id=r["user_id"],
                    agent_name=r["agent_name"],
                    title=r["title"],
                    summary=r["summary"],
                    metadata=json.loads(r["metadata"] or "{}"),
                    created_at=r["created_at"],
                    updated_at=r["updated_at"]
                )
                for r in rows
            ]
    
    def update_conversation(
        self,
        conversation_id: str,
        title: Optional[str] = None,
        summary: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Update a conversation."""
        with self._get_connection() as conn:
            updates = ["updated_at = CURRENT_TIMESTAMP"]
            params = []
            
            if title is not None:
                updates.append("title = ?")
                params.append(title)
            if summary is not None:
                updates.append("summary = ?")
                params.append(summary)
            if metadata is not None:
                updates.append("metadata = ?")
                params.append(json.dumps(metadata))
            
            params.append(conversation_id)
            
            cursor = conn.execute(
                f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?",
                params
            )
            conn.commit()
            
            return cursor.rowcount > 0
    
    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and its messages."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,)
            )
            conn.commit()
            
            deleted = cursor.rowcount > 0
            if deleted:
                logger.debug(f"Deleted conversation {conversation_id}")
            
            return deleted
    
    # Message CRUD
    
    def add_message(
        self,
        conversation_id: str,
        role: MessageRole,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        tokens: int = 0
    ) -> Message:
        """Add a message to a conversation."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """INSERT INTO messages 
                   (conversation_id, role, content, metadata, tokens)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    conversation_id,
                    role.value,
                    content,
                    json.dumps(metadata or {}),
                    tokens
                )
            )
            message_id = cursor.lastrowid
            
            # Update conversation timestamp
            conn.execute(
                "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (conversation_id,)
            )
            conn.commit()
        
        return Message(
            id=message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            metadata=metadata or {},
            tokens=tokens
        )
    
    def get_messages(
        self,
        conversation_id: str,
        limit: Optional[int] = None,
        before_id: Optional[int] = None
    ) -> List[Message]:
        """Get messages from a conversation."""
        with self._get_connection() as conn:
            query = "SELECT * FROM messages WHERE conversation_id = ?"
            params = [conversation_id]
            
            if before_id:
                query += " AND id < ?"
                params.append(before_id)
            
            query += " ORDER BY created_at"
            
            if limit:
                query += " LIMIT ?"
                params.append(limit)
            
            rows = conn.execute(query, params).fetchall()
            
            return [
                Message(
                    id=r["id"],
                    conversation_id=r["conversation_id"],
                    role=MessageRole(r["role"]),
                    content=r["content"],
                    metadata=json.loads(r["metadata"] or "{}"),
                    tokens=r["tokens"],
                    created_at=r["created_at"]
                )
                for r in rows
            ]
    
    # Search
    
    def search_messages(
        self,
        query: str,
        user_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """Full-text search across messages."""
        with self._get_connection() as conn:
            # Build query with optional filters
            sql = """
                SELECT m.*, c.user_id, c.agent_name, c.title as conversation_title,
                       snippet(messages_fts, 0, '<mark>', '</mark>', '...', 32) as snippet
                FROM messages_fts fts
                JOIN messages m ON fts.rowid = m.id
                JOIN conversations c ON m.conversation_id = c.id
                WHERE messages_fts MATCH ?
            """
            params = [query]
            
            if user_id:
                sql += " AND c.user_id = ?"
                params.append(user_id)
            if agent_name:
                sql += " AND c.agent_name = ?"
                params.append(agent_name)
            
            sql += " ORDER BY rank LIMIT ?"
            params.append(limit)
            
            rows = conn.execute(sql, params).fetchall()
            
            return [
                {
                    "message_id": r["id"],
                    "conversation_id": r["conversation_id"],
                    "conversation_title": r["conversation_title"],
                    "role": r["role"],
                    "content": r["content"],
                    "snippet": r["snippet"],
                    "created_at": r["created_at"]
                }
                for r in rows
            ]
    
    # Statistics
    
    def get_stats(
        self,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get usage statistics."""
        with self._get_connection() as conn:
            if user_id:
                conv_count = conn.execute(
                    "SELECT COUNT(*) FROM conversations WHERE user_id = ?",
                    (user_id,)
                ).fetchone()[0]
                msg_count = conn.execute(
                    """SELECT COUNT(*) FROM messages m
                       JOIN conversations c ON m.conversation_id = c.id
                       WHERE c.user_id = ?""",
                    (user_id,)
                ).fetchone()[0]
                total_tokens = conn.execute(
                    """SELECT COALESCE(SUM(m.tokens), 0) FROM messages m
                       JOIN conversations c ON m.conversation_id = c.id
                       WHERE c.user_id = ?""",
                    (user_id,)
                ).fetchone()[0]
            else:
                conv_count = conn.execute(
                    "SELECT COUNT(*) FROM conversations"
                ).fetchone()[0]
                msg_count = conn.execute(
                    "SELECT COUNT(*) FROM messages"
                ).fetchone()[0]
                total_tokens = conn.execute(
                    "SELECT COALESCE(SUM(tokens), 0) FROM messages"
                ).fetchone()[0]
            
            return {
                "conversation_count": conv_count,
                "message_count": msg_count,
                "total_tokens": total_tokens
            }
    
    def close(self) -> None:
        """Close the database connection."""
        if hasattr(self._local, "conn") and self._local.conn:
            self._local.conn.close()
            self._local.conn = None


# Global store
_store: Optional[ConversationStore] = None


def get_conversation_store(db_path: str = "conversations.db") -> ConversationStore:
    """Get the global conversation store."""
    global _store
    if _store is None:
        _store = ConversationStore(db_path)
    return _store
