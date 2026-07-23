"""FastAPI application factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.api.exceptions import geogate_exception_handler, unhandled_exception_handler
from app.core.exceptions import GeoGATEError
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.database.sqlite import SQLiteDatabase
from app.rag.factory import RAGComponents
from app.document_loader.service import DocumentIngestionService
from app.services.indexer import IndexerService


def create_application(settings: Settings | None = None) -> FastAPI:
    """Build and configure the API application."""
    active_settings = settings or get_settings()
    configure_logging(active_settings)
    logger = get_logger(__name__)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        from app.core.startup import run_startup_validation
        if active_settings.startup_validation_enabled:
            report = run_startup_validation(active_settings)
            application.state.startup_report = report
            if not report.ready:
                logger.error("Startup validation failed; background initialization was skipped.")
                yield
                logger.info("Application shutdown completed")
                return
        else:
            logger.info("Startup validation disabled by configuration")

        database = SQLiteDatabase(active_settings.database_url)
        database.initialize()
        
        # Auto-index resources on startup
        try:
            logger.info("Starting auto-indexing of resources...")
            components = RAGComponents(active_settings)
            application.state.rag_components = components
            ingestion = DocumentIngestionService(repository=components.embedding_pipeline._repository, settings=active_settings)
            indexer = IndexerService(
                repository=components.embedding_pipeline._repository,
                ingestion_service=ingestion,
                embedding_pipeline=components.embedding_pipeline,
                settings=active_settings,
            )
            results = indexer.run_auto_indexer()
            logger.info(f"Auto-indexing completed: {results}")
        except Exception as e:
            logger.error("Auto-indexing failed during startup", exc_info=e)
            
        logger.info("Application startup completed", extra={"environment": active_settings.app_env})
        yield
        logger.info("Application shutdown completed")

    application = FastAPI(
        title=active_settings.app_name,
        version="0.1.0",
        description="Foundation API for the future GeoGATE AI platform.",
        debug=active_settings.debug,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(api_router, prefix=active_settings.api_v1_prefix)
    
    # Exception handlers
    application.add_exception_handler(GeoGATEError, geogate_exception_handler)
    application.add_exception_handler(Exception, unhandled_exception_handler)
    
    return application
