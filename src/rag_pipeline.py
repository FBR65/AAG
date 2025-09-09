"""RAG Pipeline with Qdrant vector database"""

import os
import uuid
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import qdrant_client
from qdrant_client import models
from qdrant_client.http import models as http_models
from config.settings import settings
from src.embedder import BGEEmbedder
from src.document_processor import DocumentChunk


@dataclass
class RAGResult:
    """RAG query result"""

    content: str
    metadata: Dict[str, Any]
    score: float
    chunk_id: str
    source_file: str


class QdrantManager:
    """Qdrant vector database manager"""

    def __init__(self, host: str = None, port: int = None, collection_name: str = None):
        self.host = host or settings.QDRANT_HOST
        self.port = port or settings.QDRANT_PORT
        self.collection_name = collection_name or settings.QDRANT_COLLECTION_NAME

        # Initialize Qdrant client
        self.client = qdrant_client.QdrantClient(host=self.host, port=self.port)

        # Initialize embedder
        self.embedder = BGEEmbedder()

        # Ensure collection exists
        self._ensure_collection()

    def _ensure_collection(self):
        """Ensure collection exists"""
        try:
            # Check if collection exists
            collections = self.client.get_collections()
            collection_names = [
                collection.name for collection in collections.collections
            ]

            if self.collection_name not in collection_names:
                # Create collection
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.embedder.get_embedding_dimension(),
                        distance=models.Distance.COSINE,
                    ),
                )
                print(f"Collection '{self.collection_name}' created successfully")
            else:
                print(f"Collection '{self.collection_name}' already exists")
        except Exception as e:
            raise Exception(f"Error ensuring collection: {e}")

    def upsert_chunks(self, chunks: List[DocumentChunk], batch_size: int = 100) -> bool:
        """Upsert document chunks into Qdrant"""
        try:
            # Prepare points
            points = []

            for chunk in chunks:
                # Generate embedding
                embedding = self.embedder.embed_query(chunk.content)

                point = models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                    vector=embedding,
                    payload={
                        "content": chunk.content,
                        "metadata": chunk.metadata,
                        "chunk_id": chunk.chunk_id,
                        "source_file": chunk.source_file,
                    },
                )
                points.append(point)

            # Upsert in batches
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                self.client.upsert(collection_name=self.collection_name, points=batch)

            print(f"Successfully upserted {len(chunks)} chunks")
            return True

        except Exception as e:
            raise Exception(f"Error upserting chunks: {e}")

    def search_similar(
        self, query: str, limit: int = 10, score_threshold: float = 0.5
    ) -> List[RAGResult]:
        """Search for similar documents"""
        try:
            # Generate query embedding
            query_embedding = self.embedder.embed_query(query)

            # Search in Qdrant
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True,
            )

            # Convert to RAGResult
            results = []
            for hit in search_result:
                payload = hit.payload

                result = RAGResult(
                    content=payload["content"],
                    metadata=payload["metadata"],
                    score=hit.score,
                    chunk_id=payload["chunk_id"],
                    source_file=payload["source_file"],
                )
                results.append(result)

            return results

        except Exception as e:
            raise Exception(f"Error searching similar documents: {e}")

    def delete_chunks_by_source(self, source_file: str) -> bool:
        """Delete all chunks from a specific source file"""
        try:
            # Get all points from this source
            points_to_delete = []

            # Use scroll to get all points
            scroll_result = self.client.scroll(
                collection_name=self.collection_name,
                with_payload=True,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldKey(
                            key="source_file",
                            match=models.MatchValue(value=source_file),
                        )
                    ]
                ),
            )

            for point in scroll_result[0]:
                points_to_delete.append(point.id)

            # Delete points
            if points_to_delete:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=points_to_delete),
                )

            print(f"Deleted {len(points_to_delete)} chunks from {source_file}")
            return True

        except Exception as e:
            raise Exception(f"Error deleting chunks: {e}")

    def get_collection_info(self) -> Dict[str, Any]:
        """Get collection information"""
        try:
            collection_info = self.client.get_collection(self.collection_name)

            return {
                "name": self.collection_name,
                "status": collection_info.status,
                "vectors_count": collection_info.vectors_count,
                "config": collection_info.config,
            }
        except Exception as e:
            raise Exception(f"Error getting collection info: {e}")

    def clear_collection(self) -> bool:
        """Clear all vectors from collection"""
        try:
            self.client.delete_collection(self.collection_name)
            self._ensure_collection()
            print(f"Collection '{self.collection_name}' cleared")
            return True
        except Exception as e:
            raise Exception(f"Error clearing collection: {e}")

    def close(self):
        """Close Qdrant client"""
        if self.client:
            self.client.close()


class RAGPipeline:
    """RAG Pipeline with Qdrant"""

    def __init__(self, qdrant_manager: QdrantManager = None):
        self.qdrant_manager = qdrant_manager or QdrantManager()
        self.embedder = BGEEmbedder()

    def add_documents(self, chunks: List[DocumentChunk]) -> bool:
        """Add documents to the vector store"""
        try:
            return self.qdrant_manager.upsert_chunks(chunks)
        except Exception as e:
            raise Exception(f"Error adding documents: {e}")

    def query(
        self, question: str, limit: int = 5, score_threshold: float = 0.5
    ) -> List[RAGResult]:
        """Query the RAG system"""
        try:
            return self.qdrant_manager.search_similar(question, limit, score_threshold)
        except Exception as e:
            raise Exception(f"Error querying RAG system: {e}")

    def get_context(
        self, question: str, limit: int = 5, score_threshold: float = 0.5
    ) -> str:
        """Get context for a question"""
        try:
            results = self.query(question, limit, score_threshold)

            if not results:
                return "No relevant documents found."

            # Format context
            context_parts = []
            for i, result in enumerate(results):
                source = result.source_file
                content = result.content
                score = result.score

                context_part = f"""[Source: {source}] (Score: {score:.3f})
{content}"""
                context_parts.append(context_part)

            return "\n\n---\n\n".join(context_parts)

        except Exception as e:
            raise Exception(f"Error getting context: {e}")

    def get_relevant_documents(
        self, question: str, limit: int = 5, score_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """Get relevant documents with metadata"""
        try:
            results = self.query(question, limit, score_threshold)

            documents = []
            for result in results:
                doc = {
                    "content": result.content,
                    "metadata": result.metadata,
                    "score": result.score,
                    "chunk_id": result.chunk_id,
                    "source_file": result.source_file,
                }
                documents.append(doc)

            return documents

        except Exception as e:
            raise Exception(f"Error getting relevant documents: {e}")

    def remove_documents(self, source_file: str) -> bool:
        """Remove documents from source file"""
        try:
            return self.qdrant_manager.delete_chunks_by_source(source_file)
        except Exception as e:
            raise Exception(f"Error removing documents: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Get RAG system status"""
        try:
            return self.qdrant_manager.get_collection_info()
        except Exception as e:
            raise Exception(f"Error getting status: {e}")

    def clear_all(self) -> bool:
        """Clear all documents"""
        try:
            return self.qdrant_manager.clear_collection()
        except Exception as e:
            raise Exception(f"Error clearing all documents: {e}")

    def close(self):
        """Close connections"""
        self.qdrant_manager.close()
