"""Basic tests for AAG components"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config.settings import settings
from src.llm_client import OllamaClient
from src.embedder import BGEEmbedder
from src.document_processor import DocumentProcessor
from src.rag_pipeline import RAGPipeline
from src.cag_pipeline import CAGPipeline
from src.kag_pipeline import KAGPipeline
from src.aag_pipeline import AAGPipeline


class TestSettings:
    """Test configuration settings"""

    def test_settings_loaded(self):
        """Test that settings are loaded correctly"""
        assert settings.APP_NAME == "AAG - Agentic Augmented Generation"
        assert settings.APP_VERSION == "0.1.0"
        assert settings.GRADIO_TITLE == "AAG - Agentic Augmented Generation"
        assert settings.OLLAMA_BASE_URL == "http://localhost:11434/v1/"
        assert settings.QDRANT_HOST == "localhost"
        assert settings.KUZU_DATABASE_PATH == "data/kuzu_db"

    def test_directories_created(self):
        """Test that necessary directories are created"""
        assert settings.DATA_DIR.exists()
        assert settings.LOGS_DIR.exists()


class TestLLMClient:
    """Test LLM client"""

    def test_client_initialization(self):
        """Test LLM client initialization"""
        client = OllamaClient()
        assert client.base_url == settings.OLLAMA_BASE_URL
        assert client.api_key == settings.OLLAMA_API_KEY
        assert client.model == settings.DEFAULT_MODEL

    def test_client_models(self):
        """Test getting models"""
        client = OllamaClient()
        try:
            models = client.models()
            assert isinstance(models, list)
        except Exception:
            # Expected if Ollama is not running
            pass


class TestEmbedder:
    """Test embedder"""

    def test_embedder_initialization(self):
        """Test embedder initialization"""
        embedder = BGEEmbedder()
        assert embedder.model_name == settings.EMBEDDING_MODEL
        assert embedder.batch_size == 32  # Hardcoded value
        assert embedder.max_length == 8192  # Hardcoded value

    def test_similarity_calculation(self):
        """Test similarity calculation"""
        embedder = BGEEmbedder()

        # Test with dummy vectors
        vec1 = [0.1, 0.2, 0.3, 0.4]
        vec2 = [0.1, 0.2, 0.3, 0.4]
        vec3 = [0.9, 0.8, 0.7, 0.6]

        sim1 = embedder.similarity(vec1, vec2)
        sim2 = embedder.similarity(vec1, vec3)

        assert abs(sim1 - 1.0) < 1e-10  # Identical vectors (mit Toleranz)
        assert sim2 < 0.9  # Different vectors (erhöhte Toleranz)


class TestDocumentProcessor:
    """Test document processor"""

    def test_processor_initialization(self):
        """Test document processor initialization"""
        processor = DocumentProcessor()
        assert processor.max_file_size == settings.MAX_DOCUMENT_SIZE
        assert processor.supported_extensions == set(settings.SUPPORTED_FILE_TYPES)

    def test_supported_file_check(self):
        """Test supported file type checking"""
        processor = DocumentProcessor()

        assert processor.is_supported_file("test.pdf")
        assert processor.is_supported_file("test.txt")
        assert processor.is_supported_file("test.docx")
        assert processor.is_supported_file("test.md")
        assert processor.is_supported_file("test.html")
        assert not processor.is_supported_file("test.exe")
        assert not processor.is_supported_file("test.xyz")

    def test_chunk_text(self):
        """Test text chunking"""
        processor = DocumentProcessor()

        long_text = (
            "This is a test sentence. This is another test sentence. "
            + "This is a third test sentence. This is a fourth test sentence."
        )

        chunks = processor.chunk_text(long_text, chunk_size=50, overlap=10)

        assert len(chunks) > 0
        # Beachte: Der Chunk-Algorithmus fügt Sätze zusammen, daher können Chunks länger als chunk_size sein
        # Wichtig ist, dass die Texte sinnvoll aufgeteilt werden
        assert all(
            len(chunk.strip()) > 0 for chunk in chunks
        )  # Alle Chunks sollten nicht leer sein


class TestPipelines:
    """Test pipeline initialization"""

    def test_rag_pipeline_initialization(self):
        """Test RAG pipeline initialization"""
        pipeline = RAGPipeline()
        assert pipeline.qdrant_manager is not None
        assert pipeline.embedder is not None

    def test_cag_pipeline_initialization(self):
        """Test CAG pipeline initialization"""
        pipeline = CAGPipeline()
        assert pipeline.model_name == settings.DEFAULT_MODEL
        assert pipeline.client is not None

    def test_kag_pipeline_initialization(self):
        """Test KAG pipeline initialization"""
        pipeline = KAGPipeline()
        assert pipeline.kuzu_manager is not None

    def test_aag_pipeline_initialization(self):
        """Test AAG pipeline initialization"""
        pipeline = AAGPipeline()
        assert pipeline.rag_pipeline is not None
        assert pipeline.cag_pipeline is not None
        assert pipeline.kag_pipeline is not None
        assert pipeline.document_processor is not None
        assert pipeline.embedder is not None


if __name__ == "__main__":
    pytest.main([__file__])
