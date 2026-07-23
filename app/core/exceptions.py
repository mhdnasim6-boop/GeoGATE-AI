"""Project-specific exception hierarchy."""


class GeoGATEError(Exception):
    """Base exception for expected application-level failures."""


class DatabaseInitializationError(GeoGATEError):
    """Raised when the local database cannot be prepared."""


class UnsupportedDocumentTypeError(GeoGATEError):
    """Raised when an ingestion request uses an unsupported file type."""


class DocumentLoadError(GeoGATEError):
    """Raised when a supported document cannot be read safely."""


class IngestionPersistenceError(GeoGATEError):
    """Raised when extracted document data cannot be stored."""


class VectorStoreError(GeoGATEError):
    """Raised when vector persistence or similarity search fails."""


class EmbeddingError(GeoGATEError):
    """Raised when an embedding provider cannot generate valid vectors."""
