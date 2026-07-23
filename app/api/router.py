"""Top-level API route registration."""

from fastapi import APIRouter, Depends

from app.api.routes.health import router as health_router
from app.api.auth import verify_api_key

api_router = APIRouter(dependencies=[Depends(verify_api_key)])
api_router.include_router(health_router, tags=["health"])
