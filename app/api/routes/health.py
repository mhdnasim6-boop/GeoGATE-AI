"""Operational health endpoints."""

from fastapi import APIRouter
from pydantic import BaseModel

from app.core.config import get_settings

router = APIRouter()


class HealthResponse(BaseModel):
    """Safe, minimal health-check response."""

    status: str
    application: str
    environment: str


@router.get("/health", response_model=HealthResponse, summary="Check API health")
def health_check() -> HealthResponse:
    """Report whether the application can serve requests."""
    settings = get_settings()
    return HealthResponse(status="ok", application=settings.app_name, environment=settings.app_env)
