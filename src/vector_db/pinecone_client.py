"""
Pinecone vector database client.
Handles document ingestion, retrieval, and management.
"""

import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Represents a search result from vector DB."""
    id: str
    score: float
    text: str
    metadata: Dict[str, Any]


class PineconeVectorDB:
    """
    Production-ready Pinecone client for vector operations.
    Supports CRUD operations and semantic search.
    """
    
    def __init__(
        self,
        api_key: str,
        index_name: str,
        dimension: int,
        metric: str = "cosine",
        namespace: str = "default"
    ):
        """
        Initialize Pinecone client using serverless setup.
        
        Args:
            api_key: Pinecone API key
            index_name: Name of the Pinecone index
            dimension: Embedding dimension
            metric: Distance metric ('cosine', 'euclidean', 'dotproduct')
            namespace: Namespace for organizing vectors
        """
        try:
            from pinecone import Pinecone, ServerlessSpec
        except ImportError:
            raise ImportError(
                "Pinecone SDK required. Install with: pip install pinecone-client"
            )
        
        self.api_key = api_key
        self.index_name = index_name
        self.dimension = dimension
        self.metric = metric
        self.namespace = namespace
        self.logger = logger
        
        # Initialize Pinecone with new client
        self.logger.info(f"Initializing Pinecone client")
        self.pc = Pinecone(api_key=api_key)
        
        # Create or connect to index
        self._setup_index()
        
        # Get index connection
        self.index = self.pc.Index(index_name)
        
        self.logger.info(f"Connected to index: {index_name}")
    
    def _setup_index(self):
        """Create index if it doesn't exist."""
        from pinecone import ServerlessSpec
        
        existing_indexes = [index.name for index in self.pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            self.logger.info(f"Creating new index: {self.index_name}")
            
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric=self.metric,
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
            
            # Wait for index to be ready
            self.logger.info("Waiting for index to be ready...")
            time.sleep(5)
        else:
            self.logger.info(f"Index {self.index_name} already exists")
    
    def upsert(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, int]:
        """
        Insert or update vectors in the index.
        
        Args:
            ids: List of unique IDs for vectors
            embeddings: Array of embedding vectors (N x D)
            texts: List of original texts
            metadata: Optional list of metadata dictionaries
            
        Returns:
            Dict containing upserted count
        """
        if len(ids) != len(embeddings) != len(texts):
            raise ValueError("ids, embeddings, and texts must have same length")
        
        self.logger.info(f"Upserting {len(ids)} vectors")
        
        # Prepare vectors for Pinecone
        vectors = []
        
        for i, (vec_id, embedding, text) in enumerate(zip(ids, embeddings, texts)):
            # Convert numpy array to list
            embedding_list = embedding.tolist()
            
            # Prepare metadata
            meta = metadata[i] if metadata and i < len(metadata) else {}
            meta['text'] = text  # Always store original text
            
            vectors.append((vec_id, embedding_list, meta))
        
        # Upsert in batches of 100 (Pinecone limit)
        batch_size = 100
        upserted_count = 0
        
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch, namespace=self.namespace)
            upserted_count += len(batch)
            
            if i + batch_size < len(vectors):
                self.logger.info(f"Upserted {upserted_count}/{len(vectors)} vectors")
        
        self.logger.info(f"Successfully upserted {upserted_count} vectors")
        
        return {"upserted": upserted_count}
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search for similar vectors.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filter_dict: Optional metadata filters
            
        Returns:
            List[SearchResult]: Top-k most similar results
        """
        self.logger.info(f"Searching for top-{top_k} results")
        
        # Convert to list for Pinecone
        query_list = query_embedding.tolist()
        
        # Perform search
        results = self.index.query(
            vector=query_list,
            top_k=top_k,
            namespace=self.namespace,
            filter=filter_dict,
            include_metadata=True
        )
        
        # Parse results
        search_results = []
        
        for match in results['matches']:
            result = SearchResult(
                id=match['id'],
                score=match['score'],
                text=match['metadata'].get('text', ''),
                metadata=match['metadata']
            )
            search_results.append(result)
        
        self.logger.info(f"Found {len(search_results)} results")
        
        return search_results
    
    def delete(self, ids: List[str]) -> Dict[str, Any]:
        """
        Delete vectors by IDs.
        
        Args:
            ids: List of vector IDs to delete
            
        Returns:
            Dict with deletion status
        """
        self.logger.info(f"Deleting {len(ids)} vectors")
        
        self.index.delete(ids=ids, namespace=self.namespace)
        
        return {"deleted": len(ids)}
    
    def delete_all(self) -> Dict[str, str]:
        """
        Delete all vectors in the namespace.
        
        Returns:
            Dict with deletion status
        """
        self.logger.warning(f"Deleting all vectors in namespace: {self.namespace}")
        
        self.index.delete(delete_all=True, namespace=self.namespace)
        
        return {"status": "all vectors deleted"}
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get index statistics.
        
        Returns:
            Dict containing index stats
        """
        stats = self.index.describe_index_stats()
        
        return {
            "total_vectors": stats.get('total_vector_count', 0),
            "dimension": stats.get('dimension', self.dimension),
            "namespaces": stats.get('namespaces', {})
        }
    
    def health_check(self) -> bool:
        """
        Check if connection is healthy.
        
        Returns:
            bool: True if healthy
        """
        try:
            self.get_stats()
            return True
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return False
    
    def __repr__(self) -> str:
        return f"PineconeVectorDB(index={self.index_name}, namespace={self.namespace})"
