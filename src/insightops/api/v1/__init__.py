"""API v1 routers."""

from insightops.api.v1.benchmarks import router as benchmarks_router
from insightops.api.v1.health import router as health_router
from insightops.api.v1.investigations import router as investigations_router

__all__ = ["benchmarks_router", "health_router", "investigations_router"]
