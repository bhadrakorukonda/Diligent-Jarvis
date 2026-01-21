"""
Configuration loader for Enterprise Jarvis.
Loads settings from YAML and environment variables.
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv


class EmbeddingConfig(BaseModel):
    """Embedding model configuration."""
    model_name: str
    device: str = "cpu"
    batch_size: int = 32
    max_seq_length: int = 256
    normalize_embeddings: bool = True


class VectorDBConfig(BaseModel):
    """Vector database configuration."""
    provider: str
    index_name: str
    dimension: int
    metric: str
    top_k: int = 5
    namespace: str = "default"


class LLMConfig(BaseModel):
    """LLM configuration."""
    provider: str
    model: str
    temperature: float = 0.7
    max_tokens: int = 500
    timeout: int = 30


class DocumentProcessingConfig(BaseModel):
    """Document processing configuration."""
    chunk_size: int
    chunk_overlap: int
    separators: list
    supported_formats: list


class APIConfig(BaseModel):
    """API server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True
    log_level: str = "info"


class UIConfig(BaseModel):
    """Streamlit UI configuration."""
    title: str
    subtitle: str
    page_icon: str
    layout: str = "centered"


class SystemConfig(BaseModel):
    """System-wide configuration."""
    log_level: str = "INFO"
    max_upload_size_mb: int = 10
    cache_enabled: bool = True


class Settings:
    """
    Central configuration manager for Enterprise Jarvis.
    Loads config from YAML and overrides with environment variables.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize settings.
        
        Args:
            config_path: Path to config.yaml file
        """
        # Load environment variables
        load_dotenv()
        
        # Determine config path
        if config_path is None:
            config_path = Path(__file__).parent / "config.yaml"
        
        # Load YAML configuration
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)
        
        # Initialize configuration sections
        self.embeddings = EmbeddingConfig(**config_data['embeddings'])
        self.vector_db = VectorDBConfig(**config_data['vector_db'])
        self.llm = LLMConfig(**config_data['llm'])
        self.document_processing = DocumentProcessingConfig(**config_data['document_processing'])
        self.api = APIConfig(**config_data['api'])
        self.ui = UIConfig(**config_data['ui'])
        self.system = SystemConfig(**config_data['system'])
        
        # Load sensitive keys from environment
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.pinecone_index_name = os.getenv("PINECONE_INDEX_NAME")
    
    def validate(self) -> bool:
        """
        Validate required environment variables are set.
        
        Returns:
            bool: True if all required keys are present
        """
        required_keys = {
            "OPENAI_API_KEY": self.openai_api_key,
            "PINECONE_API_KEY": self.pinecone_api_key,
            "PINECONE_INDEX_NAME": self.pinecone_index_name
        }
        
        missing = [k for k, v in required_keys.items() if not v]
        
        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
        
        return True
    
    def __repr__(self) -> str:
        return f"Settings(embeddings={self.embeddings.model_name}, llm={self.llm.model})"


# Global settings instance
settings = Settings()
