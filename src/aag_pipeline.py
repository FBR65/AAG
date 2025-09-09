"""AAG - Agentic Augmented Generation Main Pipeline"""

import json
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import uuid
from config.settings import settings
from src.llm_client import get_client
from src.rag_pipeline import RAGPipeline
from src.cag_pipeline import CAGPipeline
from src.kag_pipeline import KAGPipeline
from src.document_processor import DocumentProcessor
from src.embedder import BGEEmbedder


@dataclass
class AAGResult:
    """AAG result combining all augmentation strategies"""

    query: str
    response: str
    rag_context: str
    cag_context: str
    kag_context: str
    metadata: Dict[str, Any]
    timestamp: datetime
    processing_time: float


class AAGPipeline:
    """Main AAG Pipeline combining RAG, CAG, and KAG"""

    def __init__(
        self,
        rag_pipeline: RAGPipeline = None,
        cag_pipeline: CAGPipeline = None,
        kag_pipeline: KAGPipeline = None,
        document_processor: DocumentProcessor = None,
    ):
        # Initialize pipelines
        self.rag_pipeline = rag_pipeline or RAGPipeline()
        self.cag_pipeline = cag_pipeline or CAGPipeline()
        self.kag_pipeline = kag_pipeline or KAGPipeline()
        self.document_processor = document_processor or DocumentProcessor()
        self.embedder = BGEEmbedder()

        # Initialize LLM client
        self.client = get_client()

        # Session management
        self.sessions = {}

        # Initialize prompts
        self.setup_prompts()

    def setup_prompts(self):
        """Setup prompts for combined augmentation"""

        # Main augmentation prompt
        self.augmentation_prompt = """You are an advanced AI assistant with access to three types of augmentation:

RETRIEVAL CONTEXT (RAG):
{rag_context}

CONTEXT AWARENESS (CAG):
{cag_context}

KNOWLEDGE GRAPH (KAG):
{kag_context}

USER QUERY: {query}

INSTRUCTIONS:
1. Use the RAG context to provide accurate, document-based answers
2. Incorporate CAG context for conversational awareness and personalization
3. Leverage KAG context for structured knowledge and relationships
4. Synthesize all three contexts to provide comprehensive, well-reasoned answers
5. Cite sources appropriately when using RAG information
6. Be aware of the conversation context from CAG
7. Use structured knowledge from KAG for better reasoning

Provide a detailed, accurate, and helpful response that integrates all available contexts."""

        # Fallback prompt when no contexts are available
        self.fallback_prompt = """Please answer the following question based on your general knowledge:

QUERY: {query}

Provide a helpful and accurate response."""

    def create_session(self, user_id: str = None) -> str:
        """Create a new session"""
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = {
            "user_id": user_id,
            "created_at": datetime.now(),
            "last_activity": datetime.now(),
            "documents_processed": [],
            "queries_processed": 0,
        }
        return session_id

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session information"""
        if session_id in self.sessions:
            self.sessions[session_id]["last_activity"] = datetime.now()
            return self.sessions[session_id]
        return None

    def process_documents(
        self, file_paths: List[str], session_id: str = None
    ) -> Dict[str, Any]:
        """Process documents and add to all pipelines"""
        try:
            start_time = time.time()

            if not file_paths:
                return {
                    "success": False,
                    "message": "No documents provided",
                    "chunks_processed": 0,
                    "rag_success": False,
                    "kag_success": False,
                    "processing_time": 0,
                }

            # Process documents
            chunks = self.document_processor.process_files(file_paths)

            if not chunks:
                return {
                    "success": False,
                    "message": "No documents could be processed",
                    "chunks_processed": 0,
                    "rag_success": False,
                    "kag_success": False,
                    "processing_time": 0,
                }

            # Add to RAG pipeline
            rag_success = self.rag_pipeline.add_documents(chunks)

            # Extract document information for KAG
            documents_for_kag = []
            for chunk in chunks:
                # Create unique document ID for KUZU (different from RAG chunk ID)
                # Use UUID to ensure uniqueness across all documents
                unique_id = str(uuid.uuid4())
                doc_id = f"doc_{unique_id}"

                doc_info = {
                    "id": doc_id,
                    "content": chunk.content,
                    "title": chunk.metadata.get("source", "Unknown"),
                    "file_type": chunk.metadata.get("file_type", "unknown"),
                    "source_file": chunk.source_file,
                }
                documents_for_kag.append(doc_info)

            # Build knowledge graph
            kag_success = self.kag_pipeline.build_knowledge_graph(documents_for_kag)

            # Update session
            if session_id and session_id in self.sessions:
                self.sessions[session_id]["documents_processed"].extend(file_paths)
                self.sessions[session_id]["last_activity"] = datetime.now()

            processing_time = time.time() - start_time

            return {
                "success": True,
                "message": "Documents processed successfully",
                "chunks_processed": len(chunks),
                "rag_success": rag_success,
                "kag_success": kag_success,
                "processing_time": processing_time,
                "session_id": session_id,
            }

        except Exception as e:
            return {
                "success": False,
                "message": f"Error processing documents: {e}",
                "chunks_processed": 0,
            }

    def process_uploaded_files(
        self, uploaded_files, session_id: str = None
    ) -> Dict[str, Any]:
        """Process uploaded files"""
        try:
            start_time = time.time()

            if not uploaded_files:
                return {
                    "success": False,
                    "message": "No documents provided",
                    "chunks_processed": 0,
                    "rag_success": False,
                    "kag_success": False,
                    "processing_time": 0,
                }

            # Process uploaded files
            chunks = self.document_processor.process_uploaded_files(uploaded_files)

            if not chunks:
                return {
                    "success": False,
                    "message": "No documents could be processed",
                    "chunks_processed": 0,
                    "rag_success": False,
                    "kag_success": False,
                    "processing_time": 0,
                }

            # Add to RAG pipeline
            rag_success = self.rag_pipeline.add_documents(chunks)

            # Extract document information for KAG
            documents_for_kag = []
            for chunk in chunks:
                # Create unique document ID for KUZU (different from RAG chunk ID)
                # Use UUID to ensure uniqueness across all documents
                unique_id = str(uuid.uuid4())
                doc_id = f"doc_{unique_id}"

                doc_info = {
                    "id": doc_id,
                    "content": chunk.content,
                    "title": chunk.metadata.get("source", "Unknown"),
                    "file_type": chunk.metadata.get("file_type", "unknown"),
                    "source_file": chunk.source_file,
                }
                documents_for_kag.append(doc_info)

            # Build knowledge graph
            kag_success = self.kag_pipeline.build_knowledge_graph(documents_for_kag)

            # Update session
            if session_id and session_id in self.sessions:
                file_names = []
                for f in uploaded_files:
                    if hasattr(f, "name"):
                        file_names.append(f.name)
                    else:
                        file_names.append(str(f))
                self.sessions[session_id]["documents_processed"].extend(file_names)
                self.sessions[session_id]["last_activity"] = datetime.now()

            processing_time = time.time() - start_time

            return {
                "success": True,
                "message": "Documents processed successfully",
                "chunks_processed": len(chunks),
                "rag_success": rag_success,
                "kag_success": kag_success,
                "processing_time": processing_time,
                "session_id": session_id,
            }

        except Exception as e:
            return {
                "success": False,
                "message": f"Error processing documents: {e}",
                "chunks_processed": 0,
                "rag_success": False,
                "kag_success": False,
                "processing_time": 0,
            }

    def query(
        self,
        question: str,
        session_id: str = None,
        rag_limit: int = 5,
        kag_limit: int = 5,
    ) -> AAGResult:
        """Process query with all augmentation strategies"""
        try:
            start_time = time.time()

            # Get or create session
            if session_id and session_id not in self.sessions:
                session_id = self.create_session()
            elif not session_id:
                session_id = self.create_session()

            # Get RAG context
            rag_context = self.rag_pipeline.get_context(question, rag_limit)

            # Get CAG context
            cag_result = self.cag_pipeline.process_query(question, session_id)
            cag_context = f"Session: {cag_result.context.session_id}\n"
            cag_context += (
                f"Preferences: {json.dumps(cag_result.context.preferences, indent=2)}\n"
            )
            cag_context += f"Recent Conversation: {cag_result.context.conversation_history[-2:] if cag_result.context.conversation_history else 'No history'}"

            # Get KAG context
            kag_context = self.kag_pipeline.get_knowledge_context(question, kag_limit)

            # Prepare augmented prompt
            if rag_context or cag_context or kag_context:
                prompt = self.augmentation_prompt.format(
                    rag_context=rag_context,
                    cag_context=cag_context,
                    kag_context=kag_context,
                    query=question,
                )
            else:
                prompt = self.fallback_prompt.format(query=question)

            # Get response from LLM
            response = self.client.chat_completion(
                [{"role": "user", "content": prompt}],
                model=settings.DEFAULT_MODEL,
                temperature=0.7,
            )

            response_text = response.choices[0]["message"]["content"]

            # Update CAG with conversation
            self.cag_pipeline.update_context(session_id, question, response_text)

            # Update session
            self.sessions[session_id]["queries_processed"] += 1
            self.sessions[session_id]["last_activity"] = datetime.now()

            # Calculate processing time
            processing_time = time.time() - start_time

            # Create result
            result = AAGResult(
                query=question,
                response=response_text,
                rag_context=rag_context,
                cag_context=cag_context,
                kag_context=kag_context,
                metadata={
                    "session_id": session_id,
                    "model": settings.DEFAULT_MODEL,
                    "rag_limit": rag_limit,
                    "kag_limit": kag_limit,
                    "processing_time": processing_time,
                    "timestamp": datetime.now().isoformat(),
                },
                timestamp=datetime.now(),
                processing_time=processing_time,
            )

            return result

        except Exception as e:
            # Create error result
            error_result = AAGResult(
                query=question,
                response=f"I apologize, but I encountered an error while processing your request: {e}",
                rag_context="",
                cag_context="",
                kag_context="",
                metadata={
                    "session_id": session_id,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat(),
                },
                timestamp=datetime.now(),
                processing_time=time.time() - start_time,
            )

            return error_result

    def get_system_status(self) -> Dict[str, Any]:
        """Get overall system status"""
        try:
            rag_status = self.rag_pipeline.get_status()
            kag_stats = self.kag_pipeline.get_knowledge_statistics()

            # Count active sessions
            active_sessions = len(self.sessions)

            return {
                "overall_status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "active_sessions": active_sessions,
                "rag_status": rag_status,
                "kag_statistics": kag_stats,
                "cag_sessions": len(self.cag_pipeline.context_windows),
            }

        except Exception as e:
            return {
                "overall_status": "error",
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
            }

    def clear_all_data(self, session_id: str = None) -> Dict[str, Any]:
        """Clear all data"""
        try:
            if session_id:
                # Clear specific session
                if session_id in self.sessions:
                    del self.sessions[session_id]
                self.cag_pipeline.clear_context(session_id)
            else:
                # Clear all data
                self.sessions.clear()
                self.cag_pipeline.cleanup_old_contexts()
                self.rag_pipeline.clear_all()
                self.kag_pipeline.clear_knowledge()

            return {
                "success": True,
                "message": "Data cleared successfully",
                "cleared_session": session_id,
            }

        except Exception as e:
            return {"success": False, "message": f"Error clearing data: {e}"}

    def get_session_history(self, session_id: str) -> List[Dict[str, Any]]:
        """Get session history"""
        if session_id in self.sessions:
            return self.cag_pipeline.get_conversation_history(session_id)
        return []

    def close(self):
        """Close all connections"""
        self.rag_pipeline.close()
        self.kag_pipeline.close()
        self.cag_pipeline.cleanup_old_contexts()
