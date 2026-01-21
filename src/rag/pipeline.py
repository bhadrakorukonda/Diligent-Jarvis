"""
End-to-end RAG pipeline orchestrating document ingestion and query answering.
Combines embedding, vector search, and LLM generation.
"""

import logging
import hashlib
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from src.document_processing import DocumentLoader, TextChunker
from src.embeddings import EmbeddingService
from src.vector_db import PineconeVectorDB
from src.llm import BaseLLM
from src.vector_db.pinecone_client import SearchResult

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Response from RAG pipeline."""
    answer: str
    sources: List[SearchResult]
    query: str
    model: str


class RAGPipeline:
    """
    Production RAG pipeline for enterprise AI assistant.
    Handles document ingestion, retrieval, and answer generation.
    """
    
    def __init__(
        self,
        embedder: EmbeddingService,
        vector_db: PineconeVectorDB,
        llm: BaseLLM,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        top_k: int = 5
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            embedder: Embedding service
            vector_db: Vector database client
            llm: Language model client
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            top_k: Number of documents to retrieve
        """
        self.embedder = embedder
        self.vector_db = vector_db
        self.llm = llm
        self.top_k = top_k
        self.logger = logger
        
        # Initialize document processing components
        self.loader = DocumentLoader()
        self.chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        self.logger.info("RAG pipeline initialized successfully")
    
    def ingest_document(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Ingest a document into the knowledge base.
        
        Args:
            file_path: Path to document file
            metadata: Optional metadata to attach
            
        Returns:
            Dict with ingestion statistics
        """
        self.logger.info(f"Ingesting document: {file_path}")
        
        # Load document
        text = self.loader.load(file_path)
        
        # Chunk text
        chunks = self.chunker.chunk(text)
        
        if not chunks:
            self.logger.warning("No chunks created from document")
            return {"chunks": 0, "status": "empty"}
        
        # Generate embeddings
        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.embed_batch(chunk_texts)
        
        # Generate unique IDs
        base_id = self._generate_doc_id(file_path)
        chunk_ids = [f"{base_id}_chunk_{i}" for i in range(len(chunks))]
        
        # Prepare metadata
        chunk_metadata = []
        for i, chunk in enumerate(chunks):
            meta = metadata.copy() if metadata else {}
            meta.update({
                "source": file_path,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "start_char": chunk.start_char,
                "end_char": chunk.end_char
            })
            chunk_metadata.append(meta)
        
        # Upsert to vector DB
        result = self.vector_db.upsert(
            ids=chunk_ids,
            embeddings=embeddings,
            texts=chunk_texts,
            metadata=chunk_metadata
        )
        
        self.logger.info(
            f"Document ingested: {result['upserted']} chunks from {file_path}"
        )
        
        return {
            "chunks": len(chunks),
            "upserted": result['upserted'],
            "status": "success"
        }
    
    def query(
        self,
        query: str,
        temperature: float = 0.7,
        max_tokens: int = 500
    ) -> RAGResponse:
        """
        Answer a query using RAG.
        
        Args:
            query: User query
            temperature: LLM temperature
            max_tokens: Maximum tokens in response
            
        Returns:
            RAGResponse: Generated answer with sources
        """
        self.logger.info(f"Processing query: {query}")
        
        # Generate query embedding
        query_embedding = self.embedder.embed_query(query)
        
        # Retrieve relevant documents
        search_results = self.vector_db.search(
            query_embedding=query_embedding,
            top_k=self.top_k
        )
        
        if not search_results:
            self.logger.warning("No relevant documents found")
            return RAGResponse(
                answer="I don't have enough information to answer that question.",
                sources=[],
                query=query,
                model=self.llm.model
            )
        
        # Build context from retrieved documents
        context = self._build_context(search_results)
        
        # Generate prompt
        prompt = self._build_prompt(query, context)
        
        # Generate answer
        llm_response = self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        self.logger.info("Query answered successfully")
        
        return RAGResponse(
            answer=llm_response.text,
            sources=search_results,
            query=query,
            model=llm_response.model
        )
    
    def _build_context(self, search_results: List[SearchResult]) -> str:
        """
        Build context string from search results.
        
        Args:
            search_results: Retrieved documents
            
        Returns:
            str: Formatted context
        """
        context_parts = []
        
        for i, result in enumerate(search_results, 1):
            source = result.metadata.get('source', 'Unknown')
            context_parts.append(
                f"[Document {i}] (Source: {source}, Relevance: {result.score:.2f})\n"
                f"{result.text}\n"
            )
        
        return "\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """
        Build prompt for LLM.
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            str: Formatted prompt
        """
        prompt = f"""You are Enterprise Jarvis, an AI assistant that helps users find information from documents.

Use the following context to answer the user's question. If the answer cannot be found in the context, say so clearly.

Context:
{context}

Question: {query}

Answer: Provide a clear, concise answer based on the context above. Include relevant details and cite sources when appropriate."""
        
        return prompt
    
    def _generate_doc_id(self, file_path: str) -> str:
        """
        Generate unique document ID from file path.
        
        Args:
            file_path: Path to document
            
        Returns:
            str: Unique document ID
        """
        # Use hash of file path as base ID
        hash_obj = hashlib.md5(file_path.encode())
        return f"doc_{hash_obj.hexdigest()[:16]}"
    
    def health_check(self) -> Dict[str, bool]:
        """
        Check health of all pipeline components.
        
        Returns:
            Dict with component health status
        """
        return {
            "embedder": self.embedder is not None,
            "vector_db": self.vector_db.health_check(),
            "llm": self.llm.health_check()
        }
    
    def __repr__(self) -> str:
        return f"RAGPipeline(embedder={self.embedder}, vector_db={self.vector_db}, llm={self.llm})"
