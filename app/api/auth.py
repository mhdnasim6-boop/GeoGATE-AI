"""Lightweight API key authentication dependency for FastAPI."""

from fastapi import Security, HTTPException, status
from fastapi.security import APIKeyHeader

from app.core.config import get_settings

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(api_key_header: str | None = Security(API_KEY_HEADER)) -> str:
    """Verify the provided API key against the configured environment key."""
    settings = get_settings()
    
    # If the app is in development and no key is provided, allow it (or you can force it always)
    # For production readiness, we enforce the key.
    if api_key_header is None or api_key_header != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Could not validate API key",
        )
    return api_key_header
