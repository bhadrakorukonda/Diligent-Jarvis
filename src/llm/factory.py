"""
LLM factory for creating provider-specific clients.
Supports easy switching between OpenAI, Azure, and local models.
"""

import logging
from typing import Optional

from .base import BaseLLM
from .openai_client import OpenAIClient

logger = logging.getLogger(__name__)


class LLMFactory:
    """
    Factory for creating LLM clients.
    Enables modular provider switching.
    """
    
    @staticmethod
    def create(
        provider: str,
        api_key: str,
        model: str,
        base_url: Optional[str] = None,
        **kwargs
    ) -> BaseLLM:
        """
        Create an LLM client based on provider.
        
        Args:
            provider: Provider name ('openai', 'azure', 'local')
            api_key: API key for the provider
            model: Model identifier
            base_url: Optional custom API endpoint
            **kwargs: Additional provider-specific parameters
            
        Returns:
            BaseLLM: Configured LLM client
            
        Raises:
            ValueError: If provider is not supported
        """
        provider = provider.lower()
        
        if provider == "openai":
            return OpenAIClient(
                api_key=api_key,
                model=model,
                base_url=base_url,
                **kwargs
            )
        
        elif provider == "azure":
            # Azure OpenAI implementation (future)
            logger.info("Azure provider selected (using OpenAI client)")
            return OpenAIClient(
                api_key=api_key,
                model=model,
                base_url=base_url,
                **kwargs
            )
        
        elif provider == "local":
            # For self-hosted LLaMA or other local models
            logger.info("Local provider selected (using OpenAI-compatible endpoint)")
            
            if not base_url:
                raise ValueError("base_url required for local provider")
            
            return OpenAIClient(
                api_key=api_key or "dummy",  # Some local servers don't need real keys
                model=model,
                base_url=base_url,
                **kwargs
            )
        
        else:
            raise ValueError(
                f"Unsupported provider: {provider}. "
                f"Supported: openai, azure, local"
            )
    
    @staticmethod
    def get_supported_providers() -> list:
        """
        Get list of supported providers.
        
        Returns:
            list: Provider names
        """
        return ["openai", "azure", "local"]
