"""API smoke tests for the foundation milestone."""

from fastapi.testclient import TestClient

from app.backend import create_application
from app.core.config import Settings


def test_health_endpoint(tmp_path):
    """The health endpoint should return safe application metadata."""
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        log_dir=tmp_path / "logs",
        cors_origins=["http://testserver"],
        startup_validation_enabled=False,
    )
    with TestClient(create_application(settings)) as client:
        response = client.get("/api/v1/health", headers={"X-API-Key": "change_this_in_production"})

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
