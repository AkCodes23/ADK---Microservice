"""
Rate Limiting Middleware for ADK Microservice
Limits request rate per client IP address.
"""
from fastapi import Request, HTTPException, status
from typing import Dict
from datetime import datetime, timedelta
from collections import defaultdict
import asyncio


class RateLimiter:
    """
    Simple in-memory rate limiter.
    For production, use Redis-based rate limiting.
    """
    
    def __init__(self, requests_per_minute: int = 60):
        """
        Initialize rate limiter.
        
        Args:
            requests_per_minute: Maximum requests allowed per minute per IP
        """
        self.requests_per_minute = requests_per_minute
        self.requests: Dict[str, list] = defaultdict(list)
        self.cleanup_task = None
    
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
        now = datetime.utcnow()
        cutoff = now - timedelta(minutes=1)
        
        # Remove old requests
        self.requests[client_ip] = [
            req_time for req_time in self.requests[client_ip]
            if req_time > cutoff
        ]
        
        # Check limit
        if len(self.requests[client_ip]) >= self.requests_per_minute:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Maximum {self.requests_per_minute} requests per minute."
            )
        
        # Add current request
        self.requests[client_ip].append(now)
        return True
    
    async def cleanup_old_entries(self):
        """Periodically cleanup old entries to prevent memory leak."""
        while True:
            await asyncio.sleep(300)  # Every 5 minutes
            now = datetime.utcnow()
            cutoff = now - timedelta(minutes=5)
            
            # Clean up IPs with no recent requests
            ips_to_remove = []
            for ip, times in self.requests.items():
                if not times or max(times) < cutoff:
                    ips_to_remove.append(ip)
            
            for ip in ips_to_remove:
                del self.requests[ip]


# Global rate limiter instance
rate_limiter = RateLimiter()


async def rate_limit_middleware(request: Request):
    """
    Middleware to check rate limits.
    
    Usage:
        @app.get("/endpoint", dependencies=[Depends(rate_limit_middleware)])
    """
    client_ip = request.client.host
    await rate_limiter.check_rate_limit(client_ip)
