"""
Document Processor
Handles extraction of text from various file formats (PDF, TXT, DOCX).
"""

import logging
from pathlib import Path
from typing import List, Tuple
import re

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    Processes various document formats and extracts text.
    Supports: PDF, TXT, DOCX
    """
    
    SUPPORTED_FORMATS = {'.pdf', '.txt', '.docx'}
    
    # Chunk settings for splitting documents
    CHUNK_SIZE = 500  # characters
    CHUNK_OVERLAP = 50  # characters
    
    @staticmethod
    def process_file(file_path: str) -> Tuple[List[str], str]:
        """
        Process a file and extract text chunks.
        
        Args:
            file_path: Path to the document file
        
        Returns:
            Tuple of (list of text chunks, original filename)
        
        Raises:
            ValueError: If file format is not supported
            FileNotFoundError: If file doesn't exist
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_ext = file_path.suffix.lower()
        
        if file_ext not in DocumentProcessor.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: {file_ext}. "
                f"Supported formats: {', '.join(DocumentProcessor.SUPPORTED_FORMATS)}"
            )
        
        logger.info(f"📄 Processing file: {file_path.name}")
        
        # Extract text based on file type
        if file_ext == '.pdf':
            text = DocumentProcessor._extract_pdf(file_path)
        elif file_ext == '.txt':
            text = DocumentProcessor._extract_txt(file_path)
        elif file_ext == '.docx':
            text = DocumentProcessor._extract_docx(file_path)
        
        # Split text into chunks
        chunks = DocumentProcessor._chunk_text(text, file_path.name)
        logger.info(f"✓ Extracted {len(chunks)} chunks from {file_path.name}")
        
        return chunks, file_path.name
    
    @staticmethod
    def _extract_pdf(file_path: Path) -> str:
        """Extract text from PDF file."""
        try:
            import PyPDF2
            
            text = ""
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page_num, page in enumerate(reader.pages):
                    try:
                        text += f"\n--- Page {page_num + 1} ---\n"
                        text += page.extract_text()
                    except Exception as e:
                        logger.warning(f"⚠ Failed to extract page {page_num + 1}: {e}")
            
            return text
        
        except ImportError:
            logger.error("✗ PyPDF2 not installed. Install with: pip install PyPDF2")
            raise
        except Exception as e:
            logger.error(f"✗ PDF extraction failed: {e}")
            raise
    
    @staticmethod
    def _extract_txt(file_path: Path) -> str:
        """Extract text from TXT file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            return text
        except Exception as e:
            logger.error(f"✗ TXT extraction failed: {e}")
            raise
    
    @staticmethod
    def _extract_docx(file_path: Path) -> str:
        """Extract text from DOCX file."""
        try:
            from docx import Document
            
            doc = Document(file_path)
            text = ""
            for para in doc.paragraphs:
                text += para.text + "\n"
            
            return text
        
        except ImportError:
            logger.error("✗ python-docx not installed. Install with: pip install python-docx")
            raise
        except Exception as e:
            logger.error(f"✗ DOCX extraction failed: {e}")
            raise
    
    @staticmethod
    def _chunk_text(text: str, filename: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Full text to chunk
            filename: Source filename (for metadata)
        
        Returns:
            List of text chunks
        """
        # Clean text
        text = text.strip()
        if not text:
            logger.warning(f"⚠ No text content found in {filename}")
            return []
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        chunks = []
        chunk_size = DocumentProcessor.CHUNK_SIZE
        chunk_overlap = DocumentProcessor.CHUNK_OVERLAP
        
        # Create chunks with overlap
        for i in range(0, len(text), chunk_size - chunk_overlap):
            chunk = text[i:i + chunk_size]
            if len(chunk.strip()) > 0:  # Only add non-empty chunks
                chunks.append(chunk)
        
        return chunks
    
    @staticmethod
    def batch_process_files(file_paths: List[str]) -> List[Tuple[str, str, str]]:
        """
        Process multiple files.
        
        Args:
            file_paths: List of file paths
        
        Returns:
            List of tuples: (text_chunk, filename, chunk_id)
        """
        all_chunks = []
        
        for file_path in file_paths:
            try:
                chunks, filename = DocumentProcessor.process_file(file_path)
                for i, chunk in enumerate(chunks):
                    all_chunks.append((chunk, filename, f"{filename}_chunk_{i}"))
            except Exception as e:
                logger.error(f"✗ Error processing {file_path}: {e}")
                continue
        
        logger.info(f"✓ Processed {len(file_paths)} files, generated {len(all_chunks)} chunks")
        return all_chunks
