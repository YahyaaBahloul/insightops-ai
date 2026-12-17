"""API v1 routers."""

from insightops.api.v1.health import router as health_router
from insightops.api.v1.investigations import router as investigations_router

__all__ = ["health_router", "investigations_router"]
