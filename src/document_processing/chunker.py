"""
Text chunking with overlap for optimal retrieval.
Implements recursive splitting strategy.
"""

import logging
from typing import List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    text: str
    index: int
    start_char: int
    end_char: int
    
    def __len__(self) -> int:
        return len(self.text)


class TextChunker:
    """
    Intelligent text chunking with overlap.
    Optimized for semantic search and retrieval.
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: List[str] = None
    ):
        """
        Initialize text chunker.
        
        Args:
            chunk_size: Target size of each chunk in characters
            chunk_overlap: Number of overlapping characters between chunks
            separators: List of separators to split on (order matters)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " "]
        self.logger = logger
    
    def chunk(self, text: str) -> List[Chunk]:
        """
        Split text into chunks with overlap.
        
        Args:
            text: Input text to chunk
            
        Returns:
            List[Chunk]: List of text chunks with metadata
        """
        if not text or len(text) == 0:
            return []
        
        self.logger.info(f"Chunking text of length {len(text)}")
        
        chunks = []
        current_pos = 0
        chunk_index = 0
        
        while current_pos < len(text):
            # Calculate chunk end position
            chunk_end = min(current_pos + self.chunk_size, len(text))
            
            # Extract chunk text
            chunk_text = text[current_pos:chunk_end]
            
            # If not at end, try to find a good breaking point
            if chunk_end < len(text):
                chunk_text = self._find_split_point(chunk_text, text[chunk_end:])
            
            # Create chunk object
            chunk = Chunk(
                text=chunk_text.strip(),
                index=chunk_index,
                start_char=current_pos,
                end_char=current_pos + len(chunk_text)
            )
            
            if chunk.text:  # Only add non-empty chunks
                chunks.append(chunk)
                chunk_index += 1
            
            # Move position forward with overlap
            current_pos += len(chunk_text) - self.chunk_overlap
            
            # Prevent infinite loops
            if current_pos <= chunk.start_char:
                current_pos = chunk.end_char
        
        self.logger.info(f"Created {len(chunks)} chunks")
        return chunks
    
    def _find_split_point(self, current_text: str, remaining_text: str) -> str:
        """
        Find optimal split point using separators.
        
        Args:
            current_text: Current chunk text
            remaining_text: Remaining text after chunk
            
        Returns:
            str: Chunk text with optimal split
        """
        # Try each separator in order
        for separator in self.separators:
            # Look for separator near the end of current chunk
            last_sep = current_text.rfind(separator)
            
            if last_sep != -1 and last_sep > len(current_text) * 0.5:
                # Found a good split point in the latter half
                return current_text[:last_sep + len(separator)]
        
        # No good separator found, return as is
        return current_text
    
    def chunk_documents(self, documents: List[str]) -> List[List[Chunk]]:
        """
        Chunk multiple documents.
        
        Args:
            documents: List of document texts
            
        Returns:
            List[List[Chunk]]: Chunks for each document
        """
        return [self.chunk(doc) for doc in documents]
