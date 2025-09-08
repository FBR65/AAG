"""bge-m3 embedding and ranking functionality"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import asyncio
import httpx
from config.settings import settings
from src.llm_client import get_client


@dataclass
class EmbeddingResult:
    """Embedding result data structure"""

    embeddings: List[List[float]]
    model: str
    usage: Dict[str, int]


class BGEEmbedder:
    """BGE-M3 embedding service"""

    def __init__(self, model_name: str = None, device: str = "cpu"):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.device = device
        self.client = get_client()
        self.batch_size = 32
        self.max_length = 8192

    def embed_documents(
        self, documents: List[str], batch_size: int = None
    ) -> EmbeddingResult:
        """Embed a list of documents"""
        batch_size = batch_size or self.batch_size

        if not documents:
            return EmbeddingResult(
                embeddings=[], model=self.model_name, usage={"total_tokens": 0}
            )

        # Process in batches
        all_embeddings = []
        total_tokens = 0

        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]

            try:
                # Use Ollama embeddings API
                response = self.client.embeddings(batch, model=self.model_name)

                # Extract embeddings
                batch_embeddings = [item["embedding"] for item in response.data]
                all_embeddings.extend(batch_embeddings)

                # Track usage
                if response.usage:
                    total_tokens += response.usage.get("total_tokens", 0)

            except Exception as e:
                raise Exception(f"Error embedding batch {i // batch_size}: {e}")

        return EmbeddingResult(
            embeddings=all_embeddings,
            model=self.model_name,
            usage={"total_tokens": total_tokens},
        )

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query"""
        try:
            response = self.client.embeddings(query, model=self.model_name)
            if response.data:
                return response.data[0]["embedding"]
            else:
                raise Exception("No embeddings returned")
        except Exception as e:
            raise Exception(f"Error embedding query: {e}")

    def embed_batch(self, texts: List[str]) -> EmbeddingResult:
        """Alias for embed_documents"""
        return self.embed_documents(texts)

    def similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings"""
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)

            # Normalize vectors
            vec1_norm = vec1 / np.linalg.norm(vec1)
            vec2_norm = vec2 / np.linalg.norm(vec2)

            # Calculate cosine similarity
            similarity = np.dot(vec1_norm, vec2_norm)
            return float(similarity)
        except Exception as e:
            raise Exception(f"Error calculating similarity: {e}")

    def batch_similarity(
        self, query_embedding: List[float], document_embeddings: List[List[float]]
    ) -> List[float]:
        """Calculate similarity between query and multiple document embeddings"""
        similarities = []

        for doc_embedding in document_embeddings:
            try:
                sim = self.similarity(query_embedding, doc_embedding)
                similarities.append(sim)
            except Exception as e:
                # Return 0 similarity for failed calculations
                similarities.append(0.0)

        return similarities

    def rank_documents(
        self, query: str, documents: List[str], top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """Rank documents by similarity to query"""
        if not documents:
            return []

        # Embed query
        query_embedding = self.embed_query(query)

        # Embed documents
        doc_embeddings_result = self.embed_documents(documents)
        doc_embeddings = doc_embeddings_result.embeddings

        # Calculate similarities
        similarities = self.batch_similarity(query_embedding, doc_embeddings)

        # Create list of (index, similarity) pairs
        indexed_similarities = list(enumerate(similarities))

        # Sort by similarity score (descending)
        indexed_similarities.sort(key=lambda x: x[1], reverse=True)

        # Return top_k results
        return indexed_similarities[:top_k]

    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        # For BGE-M3, the dimension is 1024
        return 1024

    def is_available(self) -> bool:
        """Check if the embedding service is available"""
        try:
            # Try to get models to check connection
            models = self.client.models()
            return True
        except Exception:
            return False
