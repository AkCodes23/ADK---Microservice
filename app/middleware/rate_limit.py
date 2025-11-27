"""
Rate Limiting Middleware for ADK Microservice
Limits request rate per client IP address.
"""
from fastapi import Request, HTTPException, status
from typing import Dict
from datetime import datetime, timedelta, timezone
from collections import defaultdict
import asyncio

from app.config import config


class RateLimiter:
    """
    Production-grade in-memory rate limiter.
    For production, use Redis-based rate limiting.
    Features:
    - Configurable requests per minute
    - Burst handling
    - Automatic cleanup
    - Enable/disable via config
    """
    
    def __init__(self):
        """Initialize rate limiter from config."""
        self._reload_config()
        self.requests: Dict[str, list] = defaultdict(list)
        self.cleanup_task = None
    
    def _reload_config(self):
        """Reload configuration values."""
        self.requests_per_minute = config.rate_limit.requests_per_minute
        self.burst_size = config.rate_limit.burst_size
        self.enabled = config.rate_limit.enabled
        self.cleanup_interval = config.rate_limit.cleanup_interval
    
    async def check_rate_limit(self, client_ip: str) -> bool:
        """
        Check if request is within rate limit.
        
        Args:
            client_ip: Client IP address
            
        Returns:
            True if within limit
            
        Raises:
            HTTPException: If rate limit exceeded
        """
        # Skip if rate limiting is disabled
        if not self.enabled:
            return True
        
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(minutes=1)
        
        # Remove old requests
        self.requests[client_ip] = [
            req_time for req_time in self.requests[client_ip]
            if req_time > cutoff
        ]
        
        # Check limit (base rate + burst)
        max_requests = self.requests_per_minute + self.burst_size
        if len(self.requests[client_ip]) >= max_requests:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Maximum {self.requests_per_minute} requests per minute.",
                headers={"Retry-After": "60"}
            )
        
        # Add current request
        self.requests[client_ip].append(now)
        return True
    
    async def cleanup_old_entries(self):
        """Periodically cleanup old entries to prevent memory leak."""
        while True:
            await asyncio.sleep(self.cleanup_interval)
            now = datetime.now(timezone.utc)
            cutoff = now - timedelta(minutes=5)
            
            # Clean up IPs with no recent requests
            ips_to_remove = []
            for ip, times in self.requests.items():
                if not times or max(times) < cutoff:
                    ips_to_remove.append(ip)
            
            for ip in ips_to_remove:
                del self.requests[ip]
    
    def get_remaining(self, client_ip: str) -> int:
        """Get remaining requests for a client."""
        if not self.enabled:
            return self.requests_per_minute
        
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(minutes=1)
        
        recent_requests = sum(1 for t in self.requests.get(client_ip, []) if t > cutoff)
        return max(0, self.requests_per_minute - recent_requests)


# Global rate limiter instance
rate_limiter = RateLimiter()


async def rate_limit_middleware(request: Request):
    """
    Middleware to check rate limits.
    
    Usage:
        @app.get("/endpoint", dependencies=[Depends(rate_limit_middleware)])
    """
    client_ip = request.client.host if request.client else "unknown"
    await rate_limiter.check_rate_limit(client_ip)
