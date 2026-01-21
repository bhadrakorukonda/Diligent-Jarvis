"""
Example script demonstrating how to use Enterprise Jarvis programmatically.
"""

import logging
from config.settings import settings
from src.embeddings import EmbeddingService
from src.vector_db import PineconeVectorDB
from src.llm import LLMFactory
from src.rag import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Example usage of Enterprise Jarvis."""
    
    try:
        # Validate settings
        logger.info("Validating configuration...")
        settings.validate()
        
        # Initialize components
        logger.info("Initializing embedding service...")
        embedder = EmbeddingService(
            model_name=settings.embeddings.model_name,
            device=settings.embeddings.device
        )
        
        logger.info("Initializing vector database...")
        vector_db = PineconeVectorDB(
            api_key=settings.pinecone_api_key,
            index_name=settings.pinecone_index_name,
            dimension=settings.vector_db.dimension
        )
        
        logger.info("Initializing LLM...")
        llm = LLMFactory.create(
            provider=settings.llm.provider,
            api_key=settings.openai_api_key,
            model=settings.llm.model
        )
        
        logger.info("Creating RAG pipeline...")
        pipeline = RAGPipeline(
            embedder=embedder,
            vector_db=vector_db,
            llm=llm
        )
        
        # Health check
        logger.info("Running health check...")
        health = pipeline.health_check()
        logger.info(f"Health status: {health}")
        
        # Example: Ingest a document
        # Uncomment if you have a document to test
        # logger.info("Ingesting document...")
        # result = pipeline.ingest_document("path/to/document.pdf")
        # logger.info(f"Ingestion result: {result}")
        
        # Example: Query
        logger.info("Testing query...")
        query = "What is Enterprise Jarvis?"
        response = pipeline.query(query)
        
        logger.info(f"\nQuery: {query}")
        logger.info(f"Answer: {response.answer}")
        logger.info(f"Sources: {len(response.sources)}")
        
        logger.info("\nExample completed successfully!")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
