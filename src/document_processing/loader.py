"""
Document loader supporting multiple file formats.
Extracts text from PDF, DOCX, TXT, and Markdown files.
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Loads and extracts text from various document formats.
    CPU-optimized, no GPU dependencies.
    """
    
    SUPPORTED_FORMATS = {'.txt', '.md', '.pdf', '.docx'}
    
    def __init__(self):
        """Initialize document loader."""
        self.logger = logger
    
    def load(self, file_path: str) -> str:
        """
        Load and extract text from a document.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            str: Extracted text content
            
        Raises:
            ValueError: If file format is not supported
            FileNotFoundError: If file doesn't exist
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        suffix = path.suffix.lower()
        
        if suffix not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {suffix}. "
                f"Supported: {', '.join(self.SUPPORTED_FORMATS)}"
            )
        
        self.logger.info(f"Loading document: {file_path}")
        
        if suffix == '.txt' or suffix == '.md':
            return self._load_text(path)
        elif suffix == '.pdf':
            return self._load_pdf(path)
        elif suffix == '.docx':
            return self._load_docx(path)
        
        raise ValueError(f"Handler not implemented for {suffix}")
    
    def _load_text(self, path: Path) -> str:
        """Load plain text or markdown file."""
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    
    def _load_pdf(self, path: Path) -> str:
        """
        Load PDF file using PyPDF2.
        CPU-only, no OCR dependencies.
        """
        try:
            import PyPDF2
        except ImportError:
            raise ImportError(
                "PyPDF2 required for PDF support. "
                "Install with: pip install PyPDF2"
            )
        
        text_parts = []
        
        with open(path, 'rb') as f:
            pdf_reader = PyPDF2.PdfReader(f)
            
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    text = page.extract_text()
                    if text.strip():
                        text_parts.append(text)
                except Exception as e:
                    self.logger.warning(f"Error extracting page {page_num}: {e}")
        
        return "\n\n".join(text_parts)
    
    def _load_docx(self, path: Path) -> str:
        """Load DOCX file using python-docx."""
        try:
            from docx import Document
        except ImportError:
            raise ImportError(
                "python-docx required for DOCX support. "
                "Install with: pip install python-docx"
            )
        
        doc = Document(path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        
        return "\n\n".join(paragraphs)
    
    @classmethod
    def is_supported(cls, file_path: str) -> bool:
        """
        Check if file format is supported.
        
        Args:
            file_path: Path to check
            
        Returns:
            bool: True if supported
        """
        suffix = Path(file_path).suffix.lower()
        return suffix in cls.SUPPORTED_FORMATS
