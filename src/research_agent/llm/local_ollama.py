"""Local Ollama client for FactForge (zero API keys, 100% offline)."""

from __future__ import annotations
import json
import logging
import time
from typing import Any, Dict, Optional, Tuple
import httpx

from src.data.text_normalization import parse_llm_json_object
from .base import BaseLLMClient

logger = logging.getLogger(__name__)


class OllamaClient(BaseLLMClient):
    """Communicates with locally running Ollama instance at localhost:11434."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "factforge-model",
        fallback_models: tuple = ("qwen2.5:7b", "llama3.1:8b", "llama3.2:3b", "qwen2.5:3b"),
        timeout: float = 60.0,
        max_retries: int = 1,
        num_predict: int = 512,
        num_ctx: int = 4096,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.fallback_models = fallback_models
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.num_predict = max(64, int(num_predict))
        self.num_ctx = max(512, int(num_ctx))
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

    def get_installed_tags(self) -> list[str]:
        """Returns full model:tag names installed in local Ollama."""
        try:
            with httpx.Client(timeout=3.0) as client:
                res = client.get(f"{self.base_url}/api/tags")
                if res.status_code == 200:
                    models_data = res.json().get("models", [])
                    return [str(m.get("name", "")).strip() for m in models_data if m.get("name")]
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

    def validate_ready(self, require_exact_model: bool = False) -> Tuple[bool, str]:
        """Verify that Ollama is reachable and a usable model tag is installed."""
        if not self.is_available():
            return (
                False,
                f"Ollama service is not reachable at {self.base_url}. Start Ollama before running live queries.",
            )

        installed_base = self.get_available_models()
        installed_tags = self.get_installed_tags()
        if not installed_base and not installed_tags:
            return (
                False,
                f"Ollama is running at {self.base_url}, but no models are installed (expected '{self.model}').",
            )

        has_target = (
            self.model in installed_base
            or any(self.model in tag for tag in installed_tags)
        )
        if has_target:
            self._active_model = self.model
            return True, f"Ollama ready with target model '{self.model}'."

        if require_exact_model:
            return (
                False,
                f"Required Ollama model '{self.model}' is not installed (installed: {installed_tags}).",
            )

        for fallback in self.fallback_models:
            name_only = fallback.split(":")[0]
            if name_only in installed_base or fallback in installed_tags:
                self._active_model = fallback
                return (
                    True,
                    f"Target model '{self.model}' missing; using installed Ollama fallback '{fallback}'.",
                )

        return (
            False,
            f"Target Ollama model '{self.model}' and fallback models {self.fallback_models} "
            f"are not installed (installed: {installed_tags}).",
        )

    @staticmethod
    def _parse_json_object(raw_text: str) -> Dict[str, Any]:
        """Parse a single JSON object from Ollama output, stripping fences/preamble safely."""
        if not (raw_text or "").strip():
            raise ValueError("Ollama returned an empty response when JSON was expected.")
        return parse_llm_json_object(raw_text, source_name="Ollama")

    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        *,
        num_predict: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Calls local Ollama with format='json', bounded generation, and transient retry."""
        model_name = self._resolve_model()
        token_cap = self.num_predict if num_predict is None else max(64, int(num_predict))
        payload: Dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.1,  # Low temperature for factual precision
                "top_p": 0.9,
                "num_predict": token_cap,
                "num_ctx": self.num_ctx,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        total_attempts = 1 + self.max_retries
        last_exc: Optional[Exception] = None
        for attempt in range(1, total_attempts + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(f"{self.base_url}/api/generate", json=payload)
                    if response.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError(
                            f"Transient HTTP {response.status_code} from Ollama",
                            request=getattr(response, "request", None),
                            response=response,
                        )
                    if response.status_code != 200:
                        raise RuntimeError(
                            f"Ollama returned HTTP {response.status_code}: {response.text}"
                        )

                    raw_json_str = response.json().get("response", "")
                    return self._parse_json_object(raw_json_str)
            except ValueError as e:
                logger.error(f"Failed to parse JSON from Ollama response ({model_name}): {e}")
                raise
            except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError, httpx.HTTPStatusError) as e:
                last_exc = e
                if attempt < total_attempts:
                    backoff = min(0.5 * attempt, 1.5)
                    logger.warning(
                        f"Ollama transient error ({model_name}, attempt {attempt}/{total_attempts}): {e}. Retrying in {backoff:.1f}s..."
                    )
                    time.sleep(backoff)
                    continue
                logger.error(f"Ollama request error ({model_name}): {e}")
                raise
            except Exception as e:
                logger.error(f"Ollama request error ({model_name}): {e}")
                raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Ollama request failed without response ({model_name}).")
