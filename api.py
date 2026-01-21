"""
FastAPI backend for Enterprise Jarvis.
Production-ready REST API with health checks and RAG endpoints.
"""

import logging
from typing import Dict, Any, List
from pathlib import Path
import tempfile
import shutil

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config.settings import settings
from src.embeddings import EmbeddingService
from src.vector_db import PineconeVectorDB
from src.llm import LLMFactory
from src.rag import RAGPipeline

# Configure logging
logging.basicConfig(
    level=settings.system.log_level,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title=settings.ui.title,
    description="Production RAG-based Enterprise AI Assistant",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
pipeline: RAGPipeline = None


# Pydantic models for request/response
class QueryRequest(BaseModel):
    """Query request model."""
    query: str = Field(..., min_length=1, description="User query")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="LLM temperature")
    max_tokens: int = Field(500, ge=50, le=2000, description="Max response tokens")


class QueryResponse(BaseModel):
    """Query response model."""
    answer: str
    query: str
    model: str
    sources: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    components: Dict[str, bool]


class IngestResponse(BaseModel):
    """Document ingestion response."""
    filename: str
    chunks: int
    status: str


@app.on_event("startup")
async def startup_event():
    """Initialize RAG pipeline on startup."""
    global pipeline
    
    logger.info("Starting Enterprise Jarvis API...")
    
    try:
        # Validate configuration
        settings.validate()
        
        # Initialize embedding service
        logger.info("Initializing embedding service...")
        embedder = EmbeddingService(
            model_name=settings.embeddings.model_name,
            device=settings.embeddings.device,
            batch_size=settings.embeddings.batch_size,
            normalize=settings.embeddings.normalize_embeddings
        )
        
        # Initialize vector database
        logger.info("Initializing vector database...")
        vector_db = PineconeVectorDB(
            api_key=settings.pinecone_api_key,
            index_name=settings.pinecone_index_name,
            dimension=settings.vector_db.dimension,
            metric=settings.vector_db.metric,
            namespace=settings.vector_db.namespace
        )
        
        # Initialize LLM
        logger.info("Initializing LLM...")
        llm = LLMFactory.create(
            provider=settings.llm.provider,
            api_key=settings.openai_api_key,
            model=settings.llm.model,
            timeout=settings.llm.timeout
        )
        
        # Create RAG pipeline
        logger.info("Creating RAG pipeline...")
        pipeline = RAGPipeline(
            embedder=embedder,
            vector_db=vector_db,
            llm=llm,
            chunk_size=settings.document_processing.chunk_size,
            chunk_overlap=settings.document_processing.chunk_overlap,
            top_k=settings.vector_db.top_k
        )
        
        logger.info("Enterprise Jarvis API started successfully!")
        
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        raise


@app.get("/", tags=["Root"])
async def root() -> Dict[str, str]:
    """Root endpoint."""
    return {
        "service": "Enterprise Jarvis",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """
    Check health of all system components.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline not initialized"
        )
    
    components = pipeline.health_check()
    
    overall_status = "healthy" if all(components.values()) else "degraded"
    
    return HealthResponse(
        status=overall_status,
        components=components
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Documents"])
async def ingest_document(file: UploadFile = File(...)) -> IngestResponse:
    """
    Ingest a document into the knowledge base.
    Supports: TXT, PDF, DOCX, MD
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline not initialized"
        )
    
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ['.txt', '.pdf', '.docx', '.md']:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {file_ext}"
        )
    
    # Save uploaded file temporarily
    temp_dir = tempfile.mkdtemp()
    temp_file_path = Path(temp_dir) / file.filename
    
    try:
        with temp_file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"Processing uploaded file: {file.filename}")
        
        # Ingest document
        result = pipeline.ingest_document(
            file_path=str(temp_file_path),
            metadata={"filename": file.filename}
        )
        
        return IngestResponse(
            filename=file.filename,
            chunks=result["chunks"],
            status=result["status"]
        )
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
    
    finally:
        # Clean up temporary file
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query(request: QueryRequest) -> QueryResponse:
    """
    Answer a query using RAG.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline not initialized"
        )
    
    try:
        logger.info(f"Received query: {request.query}")
        
        # Process query
        response = pipeline.query(
            query=request.query,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        
        # Format sources
        sources = [
            {
                "text": src.text,
                "score": src.score,
                "metadata": src.metadata
            }
            for src in response.sources
        ]
        
        return QueryResponse(
            answer=response.answer,
            query=response.query,
            model=response.model,
            sources=sources
        )
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.get("/stats", tags=["Statistics"])
async def get_stats() -> Dict[str, Any]:
    """
    Get vector database statistics.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline not initialized"
        )
    
    try:
        stats = pipeline.vector_db.get_stats()
        return stats
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.reload,
        log_level=settings.api.log_level
    )
