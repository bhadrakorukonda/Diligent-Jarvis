"""
CPU-optimized embedding service using SentenceTransformers.
No PyTorch GPU dependencies, designed for AMD CPU hardware.
"""

import logging
import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Generate embeddings using SentenceTransformers on CPU.
    Optimized for low latency and production deployment.
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        normalize: bool = True
    ):
        """
        Initialize embedding service.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to use ('cpu' for AMD hardware)
            batch_size: Batch size for encoding
            normalize: Whether to normalize embeddings to unit length
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize = normalize
        self.logger = logger
        
        self.logger.info(f"Loading embedding model: {model_name} on {device}")
        
        # Load model with CPU optimization
        self.model = SentenceTransformer(model_name, device=device)
        
        # Get embedding dimension
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        self.logger.info(
            f"Model loaded successfully. Dimension: {self.dimension}"
        )
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            np.ndarray: Embedding vector
        """
        if not text or not text.strip():
            # Return zero vector for empty text
            return np.zeros(self.dimension, dtype=np.float32)
        
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False
        )
        
        return embedding.astype(np.float32)
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts in batches.
        
        Args:
            texts: List of input texts
            
        Returns:
            np.ndarray: Array of embedding vectors (N x D)
        """
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, self.dimension)
        
        self.logger.info(f"Embedding batch of {len(texts)} texts")
        
        # Filter empty texts but keep track of indices
        valid_texts = []
        valid_indices = []
        
        for i, text in enumerate(texts):
            if text and text.strip():
                valid_texts.append(text)
                valid_indices.append(i)
        
        if not valid_texts:
            # All texts were empty
            return np.zeros((len(texts), self.dimension), dtype=np.float32)
        
        # Generate embeddings for valid texts
        embeddings = self.model.encode(
            valid_texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=len(valid_texts) > 100
        )
        
        # Create result array with zeros for empty texts
        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        result[valid_indices] = embeddings
        
        return result
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a search query.
        Alias for embed_text for semantic clarity.
        
        Args:
            query: Search query text
            
        Returns:
            np.ndarray: Query embedding vector
        """
        return self.embed_text(query)
    
    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            float: Similarity score (0 to 1)
        """
        # Embeddings should already be normalized if self.normalize=True
        if self.normalize:
            return float(np.dot(embedding1, embedding2))
        else:
            # Manual cosine similarity
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return float(np.dot(embedding1, embedding2) / (norm1 * norm2))
    
    def get_dimension(self) -> int:
        """
        Get embedding dimension.
        
        Returns:
            int: Embedding vector dimension
        """
        return self.dimension
    
    def __repr__(self) -> str:
        return f"EmbeddingService(model={self.model_name}, dim={self.dimension}, device={self.device})"
