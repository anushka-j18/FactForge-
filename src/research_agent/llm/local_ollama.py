"""Local Ollama client for FactForge (zero API keys, 100% offline)."""

from __future__ import annotations
import json
import logging
from typing import Any, Dict, Optional
import httpx

from .base import BaseLLMClient

logger = logging.getLogger(__name__)


class OllamaClient(BaseLLMClient):
    """Communicates with locally running Ollama instance at localhost:11434."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "factforge-model",
        fallback_models: tuple = ("qwen2.5:7b", "llama3.1:8b", "llama3.2:3b", "qwen2.5:3b"),
        timeout: float = 60.0
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.fallback_models = fallback_models
        self.timeout = timeout
        self._active_model: Optional[str] = None

    def is_available(self) -> bool:
        """Checks if Ollama server is running locally."""
        try:
            with httpx.Client(timeout=2.0) as client:
                res = client.get(f"{self.base_url}/api/tags")
                return res.status_code == 200
        except Exception:
            return False

    def get_available_models(self) -> list[str]:
        """Returns list of models installed in local Ollama."""
        try:
            with httpx.Client(timeout=3.0) as client:
                res = client.get(f"{self.base_url}/api/tags")
                if res.status_code == 200:
                    models_data = res.json().get("models", [])
                    return [m.get("name", "").split(":")[0] for m in models_data]
        except Exception:
            pass
        return []

    def _resolve_model(self) -> str:
        """Determines the best available model on the local system."""
        if self._active_model:
            return self._active_model

        installed = self.get_available_models()
        # If user has the fine-tuned factforge-model installed, use it!
        if self.model in installed or any(self.model in m for m in installed):
            self._active_model = self.model
            return self._active_model

        # Otherwise check for common base models
        for fallback in self.fallback_models:
            name_only = fallback.split(":")[0]
            if name_only in installed:
                self._active_model = fallback
                logger.info(f"Using installed Ollama fallback model: {fallback}")
                return self._active_model

        # Default to specified model
        self._active_model = self.model
        return self._active_model

    def generate_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Calls local Ollama with format='json' and parses the output."""
        model_name = self._resolve_model()
        payload = {
            "model": model_name,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.1,  # Low temperature for factual precision
                "top_p": 0.9,
            }
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(f"{self.base_url}/api/generate", json=payload)
                if response.status_code != 200:
                    raise RuntimeError(f"Ollama returned HTTP {response.status_code}: {response.text}")

                raw_json_str = response.json().get("response", "{}")
                return json.loads(raw_json_str)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON from Ollama response: {e}")
            return {}
        except Exception as e:
            logger.error(f"Ollama request error: {e}")
            raise
