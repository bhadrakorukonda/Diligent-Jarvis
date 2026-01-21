"""
Base LLM interface for modular provider support.
Enables easy swapping between OpenAI, Azure, and local models.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class LLMResponse:
    """Standardized LLM response."""
    text: str
    model: str
    usage: Dict[str, int]
    finish_reason: str


class BaseLLM(ABC):
    """
    Abstract base class for LLM providers.
    Ensures consistent interface across different backends.
    """
    
    @abstractmethod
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
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Provider-specific parameters
            
        Returns:
            LLMResponse: Standardized response
        """
        pass
    
    @abstractmethod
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
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Provider-specific parameters
            
        Returns:
            LLMResponse: Standardized response
        """
        pass
    
    @abstractmethod
    def health_check(self) -> bool:
        """
        Check if LLM service is available.
        
        Returns:
            bool: True if healthy
        """
        pass
