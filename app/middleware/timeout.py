"""
Request Timeout Middleware for ADK Microservice
Prevents long-running requests from blocking resources.
"""
import asyncio
from fastapi import Request, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response, JSONResponse

from app.config import config
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class TimeoutMiddleware(BaseHTTPMiddleware):
    """
    Middleware that enforces request timeouts.
    Prevents requests from running indefinitely.
    """
    
    def __init__(self, app, default_timeout: float = None):
        super().__init__(app)
        self.default_timeout = default_timeout or config.request_timeout.default_timeout
    
    async def dispatch(self, request: Request, call_next) -> Response:
        """Handle request with timeout."""
        # Determine timeout based on path
        timeout = self._get_timeout_for_path(request.url.path)
        
        try:
            # Create task for the actual request handling
            task = asyncio.create_task(call_next(request))
            return await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except asyncio.TimeoutError:
            # Cancel the task if still running
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            
            logger.warning(
                f"Request timeout after {timeout}s: {request.method} {request.url.path}"
            )
            return JSONResponse(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                content={"detail": f"Request timed out after {timeout} seconds"}
            )
        except Exception:
            # Re-raise any other exceptions
            raise
    
    def _get_timeout_for_path(self, path: str) -> float:
        """Get appropriate timeout based on request path."""
        # Agent endpoints get longer timeout
        if "/agents/" in path and "/run" in path:
            return config.request_timeout.agent_timeout
        
        # Health checks get short timeout
        if path in ("/health", "/memory/health"):
            return config.request_timeout.health_timeout
        
        return self.default_timeout
