"""Configuration settings for AAG application"""

import os
from pathlib import Path


class Settings:
    """Application settings"""

    # Application settings
    APP_NAME = "AAG - Agentic Augmented Generation"
    APP_VERSION = "0.1.0"
    DEBUG = False

    # Gradio settings
    GRADIO_TITLE = "AAG - Agentic Augmented Generation"
    GRADIO_DESCRIPTION = (
        "Kombiniert RAG, CAG und KAG für intelligente Dokumentenanalyse"
    )
    GRADIO_SERVER_NAME = "0.0.0.0"
    GRADIO_SERVER_PORT = 7860
    GRADIO_SHARE = False

    # Ollama settings
    OLLAMA_BASE_URL = "http://localhost:11434/v1/"
    OLLAMA_API_KEY = "ollama"
    DEFAULT_MODEL = "qwen2.5:latest"
    EMBEDDING_MODEL = "bge-m3"

    # Qdrant settings
    QDRANT_HOST = "localhost"
    QDRANT_PORT = 6333
    QDRANT_COLLECTION_NAME = "aag_documents"

    # KUZU settings
    KUZU_DATABASE_PATH = "data/kuzu_db"

    # Document processing settings
    SUPPORTED_FILE_TYPES = [".pdf", ".txt", ".docx", ".md", ".html"]
    MAX_DOCUMENT_SIZE = 50 * 1024 * 1024  # 50MB
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

    # Embedding settings
    EMBEDDING_BATCH_SIZE = 32
    EMBEDDING_MAX_LENGTH = 8192

    # Search settings
    SEARCH_LIMIT = 10
    SEARCH_SCORE_THRESHOLD = 0.5

    # CAG settings
    CAG_MAX_HISTORY = 10
    CAG_CONTEXT_CLEANUP_HOURS = 24

    # API settings
    API_TIMEOUT = 60.0
    API_RETRIES = 3

    # Paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    LOGS_DIR = BASE_DIR / "logs"

    def __init__(self):
        """Initialize settings and create directories"""
        # Create necessary directories
        self.DATA_DIR.mkdir(exist_ok=True)
        self.LOGS_DIR.mkdir(exist_ok=True)

        # Override with environment variables if available
        self._load_from_env()

    def _load_from_env(self):
        """Load settings from environment variables"""
        # Gradio settings
        self.GRADIO_SERVER_NAME = os.getenv(
            "GRADIO_SERVER_NAME", self.GRADIO_SERVER_NAME
        )
        self.GRADIO_SERVER_PORT = int(
            os.getenv("GRADIO_SERVER_PORT", self.GRADIO_SERVER_PORT)
        )
        self.GRADIO_SHARE = os.getenv("GRADIO_SHARE", "false").lower() == "true"

        # Ollama settings
        self.OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", self.OLLAMA_BASE_URL)
        self.OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", self.OLLAMA_API_KEY)
        self.DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", self.DEFAULT_MODEL)
        self.EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", self.EMBEDDING_MODEL)

        # Qdrant settings
        self.QDRANT_HOST = os.getenv("QDRANT_HOST", self.QDRANT_HOST)
        self.QDRANT_PORT = int(os.getenv("QDRANT_PORT", self.QDRANT_PORT))
        self.QDRANT_COLLECTION_NAME = os.getenv(
            "QDRANT_COLLECTION_NAME", self.QDRANT_COLLECTION_NAME
        )

        # KUZU settings
        self.KUZU_DATABASE_PATH = os.getenv(
            "KUZU_DATABASE_PATH", self.KUZU_DATABASE_PATH
        )

        # Document processing settings
        max_size = os.getenv("MAX_DOCUMENT_SIZE")
        if max_size:
            self.MAX_DOCUMENT_SIZE = int(max_size)

        self.CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", self.CHUNK_SIZE))
        self.CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", self.CHUNK_OVERLAP))

        # Search settings
        self.SEARCH_LIMIT = int(os.getenv("SEARCH_LIMIT", self.SEARCH_LIMIT))
        self.SEARCH_SCORE_THRESHOLD = float(
            os.getenv("SEARCH_SCORE_THRESHOLD", self.SEARCH_SCORE_THRESHOLD)
        )

        # API settings
        timeout = os.getenv("API_TIMEOUT")
        if timeout:
            self.API_TIMEOUT = float(timeout)

        self.API_RETRIES = int(os.getenv("API_RETRIES", self.API_RETRIES))

    def get_qdrant_url(self) -> str:
        """Get Qdrant connection URL"""
        return f"http://{self.QDRANT_HOST}:{self.QDRANT_PORT}"

    def get_kuzu_database_path(self) -> str:
        """Get KUZU database path"""
        return str(self.DATA_DIR / self.KUZU_DATABASE_PATH)

    def to_dict(self) -> dict:
        """Convert settings to dictionary"""
        return {
            "app_name": self.APP_NAME,
            "app_version": self.APP_VERSION,
            "debug": self.DEBUG,
            "gradio": {
                "title": self.GRADIO_TITLE,
                "description": self.GRADIO_DESCRIPTION,
                "server_name": self.GRADIO_SERVER_NAME,
                "server_port": self.GRADIO_SERVER_PORT,
                "share": self.GRADIO_SHARE,
            },
            "ollama": {
                "base_url": self.OLLAMA_BASE_URL,
                "api_key": self.OLLAMA_API_KEY,
                "default_model": self.DEFAULT_MODEL,
                "embedding_model": self.EMBEDDING_MODEL,
            },
            "qdrant": {
                "host": self.QDRANT_HOST,
                "port": self.QDRANT_PORT,
                "collection_name": self.QDRANT_COLLECTION_NAME,
                "url": self.get_qdrant_url(),
            },
            "kuzu": {"database_path": self.get_kuzu_database_path()},
            "document_processing": {
                "supported_file_types": self.SUPPORTED_FILE_TYPES,
                "max_document_size": self.MAX_DOCUMENT_SIZE,
                "chunk_size": self.CHUNK_SIZE,
                "chunk_overlap": self.CHUNK_OVERLAP,
            },
            "embedding": {
                "batch_size": self.EMBEDDING_BATCH_SIZE,
                "max_length": self.EMBEDDING_MAX_LENGTH,
            },
            "search": {
                "limit": self.SEARCH_LIMIT,
                "score_threshold": self.SEARCH_SCORE_THRESHOLD,
            },
            "cag": {
                "max_history": self.CAG_MAX_HISTORY,
                "context_cleanup_hours": self.CAG_CONTEXT_CLEANUP_HOURS,
            },
            "api": {"timeout": self.API_TIMEOUT, "retries": self.API_RETRIES},
        }


# Global settings instance
settings = Settings()
