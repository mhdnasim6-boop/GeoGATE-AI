"""ASGI entry point for the GeoGATE AI API."""

from app.backend import create_application

app = create_application()
