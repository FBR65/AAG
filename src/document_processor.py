"""Document processing for multiple file formats"""

import os
import tempfile
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
import PyPDF2
import docx
from bs4 import BeautifulSoup
import markdown
import re
from config.settings import settings


@dataclass
class DocumentChunk:
    """Document chunk data structure"""

    content: str
    metadata: Dict[str, Any]
    chunk_id: str
    source_file: str


class DocumentProcessor:
    """Process documents in various formats"""

    def __init__(self, max_file_size: int = None):
        self.max_file_size = max_file_size or settings.MAX_DOCUMENT_SIZE
        self.supported_extensions = set(settings.SUPPORTED_FILE_TYPES)

    def is_supported_file(self, file_path: str) -> bool:
        """Check if file is supported"""
        return Path(file_path).suffix.lower() in self.supported_extensions

    def validate_file_size(self, file_path: str) -> bool:
        """Validate file size"""
        file_size = os.path.getsize(file_path)
        return file_size <= self.max_file_size

    def extract_text_from_pdf(self, file_path: str) -> List[str]:
        """Extract text from PDF file"""
        try:
            with open(file_path, "rb") as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text_parts = []

                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = page.extract_text()
                        if text:
                            text_parts.append(text)
                    except Exception as e:
                        print(f"Error extracting text from page {page_num}: {e}")
                        continue

                return text_parts
        except Exception as e:
            raise Exception(f"Error reading PDF file: {e}")

    def extract_text_from_docx(self, file_path: str) -> List[str]:
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(file_path)
            paragraphs = []

            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)

            return paragraphs
        except Exception as e:
            raise Exception(f"Error reading DOCX file: {e}")

    def extract_text_from_txt(
        self, file_path: str, encoding: str = "utf-8"
    ) -> List[str]:
        """Extract text from TXT file"""
        try:
            with open(file_path, "r", encoding=encoding) as file:
                content = file.read()
                # Split by lines and filter empty lines
                lines = [line.strip() for line in content.split("\n") if line.strip()]
                return lines
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, "r", encoding="latin-1") as file:
                    content = file.read()
                    lines = [
                        line.strip() for line in content.split("\n") if line.strip()
                    ]
                    return lines
            except Exception as e:
                raise Exception(f"Error reading TXT file: {e}")
        except Exception as e:
            raise Exception(f"Error reading TXT file: {e}")

    def extract_text_from_md(self, file_path: str) -> List[str]:
        """Extract text from Markdown file"""
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                md_content = file.read()

            # Convert markdown to HTML
            html_content = markdown.markdown(md_content)

            # Extract text from HTML
            soup = BeautifulSoup(html_content, "html.parser")
            text_parts = []

            # Extract text from various HTML elements
            for element in soup.find_all(
                ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote"]
            ):
                if element.get_text().strip():
                    text_parts.append(element.get_text().strip())

            return text_parts
        except Exception as e:
            raise Exception(f"Error reading Markdown file: {e}")

    def extract_text_from_html(self, file_path: str) -> List[str]:
        """Extract text from HTML file"""
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                html_content = file.read()

            soup = BeautifulSoup(html_content, "html.parser")

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            # Extract text
            text = soup.get_text()

            # Split into lines and clean up
            lines = []
            for line in text.split("\n"):
                line = line.strip()
                if line:
                    lines.append(line)

            return lines
        except Exception as e:
            raise Exception(f"Error reading HTML file: {e}")

    def extract_text_from_file(self, file_path: str) -> List[str]:
        """Extract text from file based on its extension"""
        if not self.is_supported_file(file_path):
            raise ValueError(f"Unsupported file type: {Path(file_path).suffix}")

        if not self.validate_file_size(file_path):
            raise ValueError(
                f"File size exceeds maximum limit: {self.max_file_size} bytes"
            )

        file_extension = Path(file_path).suffix.lower()

        try:
            if file_extension == ".pdf":
                return self.extract_text_from_pdf(file_path)
            elif file_extension == ".docx":
                return self.extract_text_from_docx(file_path)
            elif file_extension == ".txt":
                return self.extract_text_from_txt(file_path)
            elif file_extension == ".md":
                return self.extract_text_from_md(file_path)
            elif file_extension == ".html":
                return self.extract_text_from_html(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
        except Exception as e:
            raise Exception(f"Error extracting text from {file_path}: {e}")

    def chunk_text(
        self, text: str, chunk_size: int = None, overlap: int = None
    ) -> List[str]:
        """Split text into chunks"""
        chunk_size = chunk_size or settings.CHUNK_SIZE
        overlap = overlap or settings.CHUNK_OVERLAP

        if not text.strip():
            return []

        # Simple chunking by sentences
        sentences = re.split(r"(?<=[.!?])\s+", text)

        chunks = []
        current_chunk = ""
        current_size = 0

        for sentence in sentences:
            sentence_size = len(sentence)

            if current_size + sentence_size <= chunk_size:
                current_chunk += sentence + " "
                current_size += sentence_size + 1  # +1 for space
            else:
                # Add current chunk if not empty
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())

                # Start new chunk with overlap
                if overlap > 0:
                    # Get words from the end of previous chunk for overlap
                    words = current_chunk.split()
                    overlap_words = words[-overlap:] if len(words) > overlap else words
                    current_chunk = " ".join(overlap_words) + " "
                    current_size = len(current_chunk)

                # Add the current sentence
                current_chunk += sentence + " "
                current_size += sentence_size + 1

        # Add the last chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

    def process_file(
        self, file_path: str, source_name: str = None
    ) -> List[DocumentChunk]:
        """Process a single file and return chunks"""
        try:
            # Extract text
            text_parts = self.extract_text_from_file(file_path)

            # Combine all text parts
            full_text = "\n".join(text_parts)

            # Chunk the text
            chunks = self.chunk_text(full_text)

            # Create document chunks
            document_chunks = []
            file_name = source_name or os.path.basename(file_path)
            file_extension = Path(file_path).suffix.lower()

            for i, chunk in enumerate(chunks):
                chunk_id = f"{file_name}_{i}"

                metadata = {
                    "source": file_name,
                    "file_type": file_extension,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "file_path": file_path,
                }

                document_chunks.append(
                    DocumentChunk(
                        content=chunk,
                        metadata=metadata,
                        chunk_id=chunk_id,
                        source_file=file_name,
                    )
                )

            return document_chunks

        except Exception as e:
            raise Exception(f"Error processing file {file_path}: {e}")

    def process_files(self, file_paths: List[str]) -> List[DocumentChunk]:
        """Process multiple files"""
        all_chunks = []

        for file_path in file_paths:
            try:
                chunks = self.process_file(file_path)
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"Warning: Failed to process {file_path}: {e}")
                continue

        return all_chunks

    def process_uploaded_files(self, uploaded_files) -> List[DocumentChunk]:
        """Process uploaded files (for web interface)"""
        print(f"DEBUG: DocumentProcessor.process_uploaded_files called")
        print(f"DEBUG: uploaded_files: {uploaded_files}")
        print(f"DEBUG: uploaded_files type: {type(uploaded_files)}")
        print(
            f"DEBUG: uploaded_files length: {len(uploaded_files) if uploaded_files else 0}"
        )

        all_chunks = []

        if not uploaded_files:
            print("DEBUG: No uploaded files provided")
            return all_chunks

        # Create temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            print(f"DEBUG: Created temp directory: {temp_dir}")

            for uploaded_file in uploaded_files:
                try:
                    print(f"DEBUG: Processing file: {uploaded_file.name}")
                    print(f"DEBUG: File type: {type(uploaded_file)}")

                    # Save uploaded file to temp directory
                    temp_path = os.path.join(temp_dir, uploaded_file.name)
                    print(f"DEBUG: Saving to: {temp_path}")

                    # Handle different types of uploaded files
                    if hasattr(uploaded_file, "getbuffer"):
                        # Standard file object with getbuffer method
                        file_content = uploaded_file.getbuffer().getvalue()
                    elif hasattr(uploaded_file, "name"):
                        # Gradio NamedString or similar
                        file_content = uploaded_file.name
                        # If it's a path, read the file directly
                        if os.path.exists(file_content):
                            with open(file_content, "rb") as f:
                                file_content = f.read()
                        else:
                            raise Exception(f"File not found: {file_content}")
                    else:
                        # Fallback: try to read as bytes
                        file_content = uploaded_file

                    with open(temp_path, "wb") as f:
                        f.write(file_content)

                    print(f"DEBUG: File saved successfully")

                    # Process the file
                    chunks = self.process_file(temp_path, uploaded_file.name)
                    print(f"DEBUG: Generated {len(chunks)} chunks")
                    all_chunks.extend(chunks)

                except Exception as e:
                    print(f"DEBUG: Exception processing {uploaded_file.name}: {e}")
                    import traceback

                    print(f"DEBUG: Full traceback: {traceback.format_exc()}")
                    continue

        print(f"DEBUG: Total chunks generated: {len(all_chunks)}")
        return all_chunks

    def get_file_info(self, file_path: str) -> Dict[str, Any]:
        """Get file information"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        stat = os.stat(file_path)
        path = Path(file_path)

        return {
            "name": path.name,
            "size": stat.st_size,
            "extension": path.suffix.lower(),
            "is_supported": self.is_supported_file(file_path),
            "is_valid_size": self.validate_file_size(file_path),
            "created_time": stat.st_ctime,
            "modified_time": stat.st_mtime,
        }
