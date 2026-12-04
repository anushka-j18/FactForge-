"""Abstract Base LLM Client for FactForge Research Agent."""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class BaseLLMClient(ABC):
    """Abstract interface for LLM inference (supports Local Ollama, Mock, or Fallback)."""

    @abstractmethod
    def generate_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Sends prompt to the model and returns parsed JSON dictionary."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if the underlying model service is reachable."""
        pass
