"""
API Authentication Middleware for ADK Microservice
Supports API key and Bearer token authentication.
"""
from fastapi import Security, HTTPException, status
from fastapi.security import APIKeyHeader, HTTPBearer, HTTPAuthorizationCredentials
from typing import Optional
import os

# API Key authentication
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

# Bearer token authentication
bearer_scheme = HTTPBearer(auto_error=False)

# Get API key from environment (if set)
VALID_API_KEY = os.getenv("API_KEY")


async def verify_api_key(api_key: Optional[str] = Security(api_key_header)) -> bool:
    """
    Verify API key authentication.
    
    Returns:
        True if authenticated, raises HTTPException if not
    """
    # If no API key is configured, allow all requests
    if not VALID_API_KEY:
        return True
    
    # If API key is configured, require it
    if not api_key or api_key != VALID_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key"
        )
    
    return True


async def verify_bearer_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme)
) -> bool:
    """
    Verify Bearer token authentication.
    
    Returns:
        True if authenticated, raises HTTPException if not
    """
    # If no API key is configured, allow all requests
    if not VALID_API_KEY:
        return True
    
    # If configured, require valid bearer token
    if not credentials or credentials.credentials != VALID_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    return True


# Optional: Combined authentication (API key OR Bearer token)
async def verify_auth(
    api_key: Optional[str] = Security(api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme)
) -> bool:
    """
    Verify authentication using either API key or Bearer token.
    """
    # If no authentication is configured, allow all
    if not VALID_API_KEY:
        return True
    
    # Check API key first
    if api_key and api_key == VALID_API_KEY:
        return True
    
    # Check bearer token
    if bearer and bearer.credentials == VALID_API_KEY:
        return True
    
    # Neither valid
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing authentication credentials"
    )
