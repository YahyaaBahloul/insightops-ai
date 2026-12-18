"""FastAPI application factory, lifespan hooks, and correlation middleware."""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from insightops.agents.tools import (
    DocumentSearchTool,
    KnowledgeGraphTool,
    SafeSQLTool,
    ToolRegistry,
)
from insightops.api.v1 import benchmarks_router, health_router, investigations_router
from insightops.api.v1.health import create_default_readiness_registry
from insightops.core.config import Settings, get_settings
from insightops.core.errors import register_exception_handlers
from insightops.core.logging import (
    bind_request_context,
    clear_request_context,
    configure_logging,
    get_logger,
)
from insightops.core.system import evaluate_system_diagnostics
from insightops.intelligence.llm import ModelProvider, OllamaModelProvider
from insightops.intelligence.retrieval import HybridRetriever
from insightops.intelligence.symbolic import SymbolicVerificationEngine
from insightops.orchestration import InvestigationOrchestrator
from insightops.persistence.database import DatabaseManager

logger = get_logger(__name__)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach X-Request-ID correlation headers and structured request logs."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        incoming_id = request.headers.get("X-Request-ID")
        request_id = (
            incoming_id.strip()[:128] if incoming_id and incoming_id.strip() else uuid4().hex
        )
        request.state.request_id = request_id
        bind_request_context(request_id=request_id)
        started = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            logger.exception(
                "http_request_failed",
                method=request.method,
                path=request.url.path,
                duration_ms=duration_ms,
            )
            raise
        else:
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            response.headers["X-Request-ID"] = request_id
            logger.info(
                "http_request_completed",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=duration_ms,
            )
            return response
        finally:
            clear_request_context()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Emit structured startup and shutdown diagnostics for the FastAPI app."""
    settings: Settings = app.state.settings
    diagnostics = evaluate_system_diagnostics(settings)
    logger.info(
        "application_starting",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env.value,
        is_native_arm64=diagnostics.is_native_arm64,
        pressure_status=diagnostics.pressure_status.value,
        available_memory_mib=diagnostics.snapshot.available_memory_mib,
        swap_used_mib=diagnostics.snapshot.swap_used_mib,
    )
    try:
        yield
    finally:
        provider: ModelProvider | None = getattr(app.state, "model_provider", None)
        if provider is not None:
            await provider.close()
        retriever: HybridRetriever | None = getattr(app.state, "retriever", None)
        if retriever is not None:
            await retriever.close()
        db_manager: DatabaseManager | None = getattr(app.state, "db_manager", None)
        if db_manager is not None:
            await db_manager.dispose()
        logger.info("application_stopping", app_name=settings.app_name)


def create_app(
    settings: Settings | None = None,
    *,
    model_provider: ModelProvider | None = None,
    retriever: HybridRetriever | None = None,
    orchestrator: InvestigationOrchestrator | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings if settings is not None else get_settings()
    configure_logging(
        log_level=resolved_settings.log_level,
        log_format=resolved_settings.log_format,
    )

    db_manager = DatabaseManager(resolved_settings)
    active_provider: ModelProvider = (
        model_provider
        if model_provider is not None
        else OllamaModelProvider.from_settings(resolved_settings)
    )
    active_retriever = (
        retriever if retriever is not None else HybridRetriever.from_settings(resolved_settings)
    )
    tool_registry = ToolRegistry(
        sql_tool=SafeSQLTool(db_manager),
        retrieval_tool=DocumentSearchTool(active_retriever),
        kg_tool=KnowledgeGraphTool(db_manager),
    )
    active_orchestrator = (
        orchestrator
        if orchestrator is not None
        else InvestigationOrchestrator(
            provider=active_provider,
            tool_registry=tool_registry,
            symbolic_engine=SymbolicVerificationEngine(),
        )
    )

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.db_manager = db_manager
    app.state.model_provider = active_provider
    app.state.retriever = active_retriever
    app.state.tool_registry = tool_registry
    app.state.orchestrator = active_orchestrator
    app.state.readiness_registry = create_default_readiness_registry(
        resolved_settings,
        db_manager=db_manager,
    )

    app.add_middleware(RequestContextMiddleware)
    if resolved_settings.cors_allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.cors_allowed_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["X-Request-ID"],
        )
    register_exception_handlers(app)
    app.include_router(health_router, prefix=resolved_settings.api_v1_prefix)
    app.include_router(investigations_router, prefix=resolved_settings.api_v1_prefix)
    app.include_router(benchmarks_router, prefix=resolved_settings.api_v1_prefix)

    return app
