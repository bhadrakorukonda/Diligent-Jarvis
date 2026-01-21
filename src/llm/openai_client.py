"""
OpenAI client implementation.
Compatible with OpenAI API and OpenAI-compatible endpoints.
"""

import logging
from typing import List, Dict, Any, Optional
import openai

from .base import BaseLLM, LLMResponse

logger = logging.getLogger(__name__)


class OpenAIClient(BaseLLM):
    """
    OpenAI API client with support for GPT models.
    Also works with OpenAI-compatible endpoints (e.g., local LLaMA).
    """
    
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-3.5-turbo",
        base_url: Optional[str] = None,
        timeout: int = 30
    ):
        """
        Initialize OpenAI client.
        
        Args:
            api_key: OpenAI API key
            model: Model identifier
            base_url: Optional custom API endpoint for local models
            timeout: Request timeout in seconds
        """
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.logger = logger
        
        # Configure OpenAI client
        openai.api_key = api_key
        
        if base_url:
            openai.api_base = base_url
            self.logger.info(f"Using custom endpoint: {base_url}")
        
        self.logger.info(f"Initialized OpenAI client with model: {model}")
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 500,
        **kwargs
    ) -> LLMResponse:
        """
        Generate text completion.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature (0.0 to 2.0)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional OpenAI parameters
            
        Returns:
            LLMResponse: Generated response
        """
        try:
            response = openai.Completion.create(
                model=self.model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=self.timeout,
                **kwargs
            )
            
            return LLMResponse(
                text=response.choices[0].text.strip(),
                model=response.model,
                usage=dict(response.usage),
                finish_reason=response.choices[0].finish_reason
            )
            
        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            raise
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 500,
        **kwargs
    ) -> LLMResponse:
        """
        Chat completion with conversation history.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (0.0 to 2.0)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional OpenAI parameters
            
        Returns:
            LLMResponse: Generated response
        """
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=self.timeout,
                **kwargs
            )
            
            return LLMResponse(
                text=response.choices[0].message.content.strip(),
                model=response.model,
                usage=dict(response.usage),
                finish_reason=response.choices[0].finish_reason
            )
            
        except Exception as e:
            self.logger.error(f"Chat completion failed: {e}")
            raise
    
    def health_check(self) -> bool:
        """
        Check if OpenAI API is accessible.
        
        Returns:
            bool: True if healthy
        """
        try:
            # Try a minimal completion
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=5,
                timeout=10
            )
            return True
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return False
    
    def __repr__(self) -> str:
        return f"OpenAIClient(model={self.model})"
