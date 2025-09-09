"""Gradio Frontend for AAG Application"""

import gradio as gr
import json
import time
from typing import List, Dict, Any, Optional
from datetime import datetime
import os
from config.settings import settings
from src.aag_pipeline import AAGPipeline
from src.document_processor import DocumentProcessor


class AAGFrontend:
    """Gradio frontend for AAG application"""

    def __init__(self):
        self.aag_pipeline = AAGPipeline()
        self.current_session = None
        self.chat_history = []

        # Initialize theme
        self.theme = gr.themes.Monochrome()

        # Create interface
        self.create_interface()

    def create_interface(self):
        """Create the Gradio interface"""

        with gr.Blocks(
            theme=self.theme,
            title=settings.GRADIO_TITLE,
        ) as self.interface:
            # Header
            gr.Markdown(f"""
            # {settings.GRADIO_TITLE}
            
            {settings.GRADIO_DESCRIPTION}
            
            ---
            """)

            # Tabs
            with gr.Tabs():
                # Tab 1: Document Upload
                with gr.TabItem("📁 Dokumenten-Upload"):
                    with gr.Column():
                        gr.Markdown("### Dokumente hochladen und verarbeiten")

                        # File upload
                        file_upload = gr.File(
                            label="Wählen Sie Dateien aus",
                            file_types=[".pdf", ".txt", ".docx", ".md", ".html"],
                            file_count="multiple",
                            height=200,
                        )

                        # Process button
                        process_button = gr.Button(
                            "🔄 Dokumente verarbeiten", variant="primary", size="lg"
                        )

                        # Status display
                        status_output = gr.Textbox(
                            label="Status",
                            placeholder="Status wird hier angezeigt...",
                            interactive=False,
                            lines=3,
                        )

                        # Statistics
                        stats_output = gr.JSON(label="Verarbeitungsstatistik")

                        # Process function
                        process_button.click(
                            fn=self.process_documents,
                            inputs=[file_upload],
                            outputs=[status_output, stats_output],
                        )

                # Tab 2: Fragen
                with gr.TabItem("❓ Fragen stellen"):
                    with gr.Column():
                        gr.Markdown("### Fragen zu den hochgeladenen Dokumenten")

                        # Chat interface
                        with gr.Row():
                            with gr.Column(scale=3):
                                chatbot = gr.Chatbot(
                                    label="Chat", height=400, show_label=True
                                )

                                with gr.Row():
                                    query_input = gr.Textbox(
                                        label="Ihre Frage",
                                        placeholder="Stellen Sie eine Frage zu den Dokumenten...",
                                        lines=2,
                                        max_lines=5,
                                    )

                                    submit_button = gr.Button(
                                        "🚀 Frage stellen", variant="primary"
                                    )

                            with gr.Column(scale=1):
                                # Context display
                                with gr.Accordion(
                                    "📊 Kontext-Informationen", open=False
                                ):
                                    rag_context = gr.Textbox(
                                        label="RAG Kontext",
                                        lines=5,
                                        max_lines=10,
                                        interactive=False,
                                    )

                                    cag_context = gr.Textbox(
                                        label="CAG Kontext",
                                        lines=5,
                                        max_lines=10,
                                        interactive=False,
                                    )

                                    kag_context = gr.Textbox(
                                        label="KAG Kontext",
                                        lines=5,
                                        max_lines=10,
                                        interactive=False,
                                    )

                                # System info
                                with gr.Accordion("ℹ️ System-Informationen", open=False):
                                    system_info = gr.JSON(label="System Status")

                        # Clear button
                        clear_button = gr.Button("🗑️ Chat leeren", variant="secondary")

                        # Submit function
                        submit_button.click(
                            fn=self.process_query,
                            inputs=[query_input],
                            outputs=[
                                chatbot,
                                rag_context,
                                cag_context,
                                kag_context,
                                system_info,
                            ],
                        )

                        # Submit on Enter
                        query_input.submit(
                            fn=self.process_query,
                            inputs=[query_input],
                            outputs=[
                                chatbot,
                                rag_context,
                                cag_context,
                                kag_context,
                                system_info,
                            ],
                        )

                        # Clear function
                        clear_button.click(
                            fn=self.clear_chat,
                            outputs=[
                                chatbot,
                                rag_context,
                                cag_context,
                                kag_context,
                                system_info,
                            ],
                        )

            # Footer
            gr.Markdown("""
            ---
            **AAG - Agentic Augmented Generation**  
            Kombiniert RAG, CAG und KAG für intelligente Dokumentenanalyse
            """)

            # Load system info on startup
            self.interface.load(fn=self.load_system_info, outputs=[system_info])

    def process_documents(self, files):
        """Process uploaded documents"""
        try:
            if not files:
                return "Keine Dateien ausgewählt.", {}

            # Debug logging
            print(f"DEBUG: Frontend.process_documents called with:")
            print(f"  - files: {files}")
            print(f"  - files type: {type(files)}")
            print(f"  - files length: {len(files) if files else 0}")
            print(f"  - current_session: {self.current_session}")

            # Process files
            result = self.aag_pipeline.process_uploaded_files(
                files, self.current_session
            )

            # Debug logging
            print(f"DEBUG: AAGPipeline result:")
            print(f"  - result: {result}")
            print(f"  - result type: {type(result)}")

            if result["success"]:
                status_msg = f"""
ERFOLGREICH verarbeitet:
- {result["chunks_processed"]} Dokument-Chunks
- RAG: {"ERFOLGREICH" if result["rag_success"] else "FEHLER"}
- KAG: {"ERFOLGREICH" if result["kag_success"] else "FEHLER"}
- Verarbeitungszeit: {result["processing_time"]:.2f}s
                """

                stats = {
                    "chunks_processed": result["chunks_processed"],
                    "rag_success": result["rag_success"],
                    "kag_success": result["kag_success"],
                    "processing_time": result["processing_time"],
                    "session_id": result.get("session_id", "N/A"),
                }

                return status_msg, stats
            else:
                error_msg = f"FEHLER: {result['message']}"
                print(f"DEBUG: {error_msg}")
                print(f"DEBUG: Result details: {result}")
                return error_msg, {}

        except Exception as e:
            error_msg = f"FEHLER bei der Verarbeitung: {str(e)}"
            print(f"DEBUG: Exception in frontend: {e}")
            import traceback

            print(f"DEBUG: Full traceback: {traceback.format_exc()}")
            return error_msg, {}

    def process_query(self, query):
        """Process user query"""
        try:
            if not query.strip():
                return self.chat_history, "", "", "", self.get_system_info()

            # Process query
            result = self.aag_pipeline.query(query, self.current_session)

            # Add to chat history
            self.chat_history.append((query, result.response))

            # Update session
            self.current_session = result.metadata.get(
                "session_id", self.current_session
            )

            return (
                self.chat_history,
                result.rag_context,
                result.cag_context,
                result.kag_context,
                self.get_system_info(),
            )

        except Exception as e:
            error_msg = f"FEHLER bei der Anfrage: {str(e)}"
            self.chat_history.append((query, error_msg))

            return (self.chat_history, "", "", "", self.get_system_info())

    def clear_chat(self):
        """Clear chat history"""
        self.chat_history = []
        return self.chat_history, "", "", "", self.get_system_info()

    def get_system_info(self):
        """Get system information"""
        try:
            status = self.aag_pipeline.get_system_status()
            return status
        except Exception as e:
            return {"error": str(e)}

    def load_system_info(self):
        """Load system information on startup"""
        return self.get_system_info()

    def launch(
        self, server_name: str = "0.0.0.0", server_port: int = 7860, share: bool = False
    ):
        """Launch the Gradio interface"""
        self.interface.launch(
            server_name=server_name,
            server_port=server_port,
            share=share,
            show_error=True,
        )


def main():
    """Main function to launch the frontend"""
    frontend = AAGFrontend()
    frontend.launch()


if __name__ == "__main__":
    main()
