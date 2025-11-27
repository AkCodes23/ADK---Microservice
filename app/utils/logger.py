import logging
import sys
import json
import uuid
from datetime import datetime, timezone
from typing import Optional
from contextvars import ContextVar
from app.config import config

# Context variable for request ID tracing
request_id_var: ContextVar[Optional[str]] = ContextVar('request_id', default=None)


def get_request_id() -> Optional[str]:
    """Get current request ID from context."""
    return request_id_var.get()


def set_request_id(request_id: str = None) -> str:
    """Set request ID in context. Generates one if not provided."""
    rid = request_id or str(uuid.uuid4())[:8]
    request_id_var.set(rid)
    return rid


class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {}
        
        if config.logging.include_timestamp:
            log_data["timestamp"] = datetime.now(timezone.utc).isoformat()
        
        if config.logging.include_level:
            log_data["level"] = record.levelname
        
        if config.logging.include_module:
            log_data["module"] = record.name
        
        if config.logging.include_request_id:
            request_id = get_request_id()
            if request_id:
                log_data["request_id"] = request_id
        
        log_data["message"] = record.getMessage()
        
        # Include exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        # Include any extra fields
        if hasattr(record, 'extra_fields'):
            log_data.update(record.extra_fields)
        
        return json.dumps(log_data)


class TextFormatter(logging.Formatter):
    """Enhanced text formatter with optional request ID."""
    
    def format(self, record: logging.LogRecord) -> str:
        # Get request ID if available
        request_id = get_request_id()
        
        if request_id and config.logging.include_request_id:
            record.request_id = f"[{request_id}] "
        else:
            record.request_id = ""
        
        return super().format(record)


def setup_logger(name: str = __name__) -> logging.Logger:
    """Setup logger with consistent formatting based on configuration."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # Remove existing handlers
    logger.handlers = []
    
    # Console handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # Choose formatter based on config
    if config.logging.format.lower() == "json":
        formatter = JSONFormatter()
    else:
        formatter = TextFormatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(request_id)s%(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    return logger


class LoggerAdapter(logging.LoggerAdapter):
    """Logger adapter that includes extra fields in structured logs."""
    
    def process(self, msg, kwargs):
        extra = kwargs.get('extra', {})
        extra['extra_fields'] = self.extra
        kwargs['extra'] = extra
        return msg, kwargs
