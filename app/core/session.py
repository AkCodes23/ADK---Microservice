from typing import Dict, List, Optional
from datetime import datetime
import uuid
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class Session:
    """Represents a conversation session."""
    
    def __init__(self, session_id: str = None, agent_name: str = None):
        self.session_id = session_id or str(uuid.uuid4())
        self.agent_name = agent_name
        self.created_at = datetime.utcnow()
        self.last_accessed = datetime.utcnow()
        self.messages = []
    
    def add_message(self, role: str, content: str):
        """Add a message to the session."""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat()
        })
        self.last_accessed = datetime.utcnow()
    
    def get_messages(self) -> List[Dict]:
        """Get all messages in the session."""
        return self.messages
    
    def clear(self):
        """Clear all messages."""
        self.messages = []
        self.last_accessed = datetime.utcnow()


class SessionManager:
    """Manages conversation sessions."""
    
    def __init__(self):
        self.sessions: Dict[str, Session] = {}
        logger.info("SessionManager initialized")
    
    def create_session(self, agent_name: str = None) -> Session:
        """Create a new session."""
        session = Session(agent_name=agent_name)
        self.sessions[session.session_id] = session
        logger.info(f"Created session {session.session_id} for agent {agent_name}")
        return session
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """Get a session by ID."""
        return self.sessions.get(session_id)
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"Deleted session {session_id}")
            return True
        return False
    
    def list_sessions(self) -> List[str]:
        """List all session IDs."""
        return list(self.sessions.keys())
    
    def cleanup_old_sessions(self, max_age_hours: int = 24):
        """Remove sessions older than max_age_hours."""
        from datetime import timedelta
        now = datetime.utcnow()
        cutoff = now - timedelta(hours=max_age_hours)
        
        to_delete = []
        for session_id, session in self.sessions.items():
            if session.last_accessed < cutoff:
                to_delete.append(session_id)
        
        for session_id in to_delete:
            self.delete_session(session_id)
        
        if to_delete:
            logger.info(f"Cleaned up {len(to_delete)} old sessions")


# Global session manager instance
session_manager = SessionManager()
