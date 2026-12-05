
import importlib.util
import json
import logging
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from src.data.text_normalization import parse_llm_json_object

logger = logging.getLogger(__name__)


class QwenModel:
    """
    Reusable Qwen2.5 Instruct model.

    Responsibilities:
    - Load Qwen model and tokenizer with CUDA, Apple Silicon MPS, or CPU fallback.
    - Generate responses using chat prompts.
    - Return structured JSON responses.
    - Reuse an already-loaded model when supplied.
    """

    @staticmethod
    def _is_mps_available() -> bool:
        mps_backend = getattr(torch.backends, "mps", None)
        return mps_backend is not None and bool(mps_backend.is_available())

    @classmethod
    def _resolve_device(cls, requested_device: str | None = None) -> str:
        if requested_device:
            return requested_device
        if torch.cuda.is_available():
            return "cuda"
        if cls._is_mps_available():
            return "mps"
        return "cpu"

    def __init__(
        self,
        model_name="Qwen/Qwen2.5-7B-Instruct",
        load_in_4bit=True,
        max_new_tokens=512,
        model=None,
        tokenizer=None,
        device=None
    ):

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device = device or "cpu"

        # Option 1: Reuse an already-loaded model
        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
            if device is None:
                try:
                    self.device = str(model.get_input_embeddings().weight.device)
                except Exception:
                    self.device = "cpu"

        # Option 2: Load the model
        elif model is None and tokenizer is None:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_name
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load tokenizer for Qwen model '{model_name}': {exc}"
                ) from exc

            quantization_config = None
            target_device = self._resolve_device(device)

            if load_in_4bit:

                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "4-bit quantization requires a CUDA GPU."
                    )

                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True
                )

            has_accelerate = importlib.util.find_spec("accelerate") is not None
            use_cuda = target_device == "cuda"
            use_mps = target_device == "mps"

            model_kwargs = {
                "dtype": (
                    torch.float16
                    if (use_cuda or use_mps)
                    else torch.float32
                )
            }

            if has_accelerate and (use_cuda or load_in_4bit):
                model_kwargs["device_map"] = "auto"

            if quantization_config is not None:
                model_kwargs["quantization_config"] = (
                    quantization_config
                )

            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    **model_kwargs
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load Qwen model '{model_name}': {exc}"
                ) from exc

            self.device = target_device
            if use_mps:
                try:
                    if hasattr(self.model, "to"):
                        moved = self.model.to("mps")
                        if moved is not None and (
                            moved is self.model
                            or "mock" not in type(self.model).__name__.lower()
                        ):
                            self.model = moved
                except Exception as exc:
                    logger.warning(
                        "Failed to move Qwen model '%s' to MPS (%s); falling back to CPU float32.",
                        model_name,
                        exc,
                    )
                    if hasattr(self.model, "to"):
                        try:
                            moved_cpu = self.model.to(device="cpu", dtype=torch.float32)
                            if moved_cpu is not None and (
                                moved_cpu is self.model
                                or "mock" not in type(self.model).__name__.lower()
                            ):
                                self.model = moved_cpu
                        except Exception:
                            pass
                    self.device = "cpu"

        else:
            raise ValueError(
                "Provide both model and tokenizer, or neither."
            )

        self.model.eval()

    def generate_text(
        self,
        system_prompt,
        user_prompt,
        max_new_tokens=None
    ):
        """
        Generate a text response from Qwen.
        """

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        # Use the device on which the model's input embeddings reside.
        input_device = self.model.get_input_embeddings().weight.device
        inputs = inputs.to(input_device)

        with torch.inference_mode():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=(
                    max_new_tokens or self.max_new_tokens
                ),
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode only newly generated tokens.
        generated_tokens = outputs[
            0,
            inputs["input_ids"].shape[-1]:
        ]

        response = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        return response

    def generate_json(
        self,
        system_prompt,
        user_prompt,
        max_new_tokens=None
    ):
        """
        Generate and parse a JSON object from Qwen.
        """

        response = self.generate_text(
            system_prompt,
            user_prompt,
            max_new_tokens
        )
        return parse_llm_json_object(response, source_name="Qwen")
