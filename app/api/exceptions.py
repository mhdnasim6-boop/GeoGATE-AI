"""FastAPI exception handlers for a clean production API experience."""

from fastapi import Request
from fastapi.responses import JSONResponse

from app.core.exceptions import GeoGATEError

async def geogate_exception_handler(request: Request, exc: Exception):
    """Catch application-level exceptions and return consistent 400 responses."""
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)},
    )

async def unhandled_exception_handler(request: Request, exc: Exception):
    """Catch unexpected errors to avoid exposing internal stack traces in production."""
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal server error occurred."},
    )
