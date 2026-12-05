
import importlib.util
import json
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)


class QwenModel:
    """
    Reusable Qwen2.5-7B-Instruct model.

    Responsibilities:
    - Load Qwen model and tokenizer.
    - Generate responses using chat prompts.
    - Return structured JSON responses.
    - Reuse an already-loaded model when supplied.
    """

    def __init__(
        self,
        model_name="Qwen/Qwen2.5-7B-Instruct",
        load_in_4bit=True,
        max_new_tokens=512,
        model=None,
        tokenizer=None
    ):

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

        # Option 1: Reuse an already-loaded model
        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer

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
            use_cuda = torch.cuda.is_available()

            model_kwargs = {
                "dtype": (
                    torch.float16
                    if use_cuda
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

    @staticmethod
    def _sanitize_complete_json_text(text: str) -> str:
        """
        Repair benign JSON formatting quirks (literal control chars inside strings
        and trailing commas before '}' or ']') without closing truncated objects.
        """
        out: list[str] = []
        in_string = False
        escaped = False
        for ch in text:
            if in_string:
                if escaped:
                    out.append(ch)
                    escaped = False
                elif ch == "\\":
                    out.append(ch)
                    escaped = True
                elif ch == '"':
                    out.append(ch)
                    in_string = False
                elif ch == "\n":
                    out.append("\\n")
                elif ch == "\r":
                    out.append("\\r")
                elif ch == "\t":
                    out.append("\\t")
                else:
                    out.append(ch)
            else:
                out.append(ch)
                if ch == '"':
                    in_string = True

        cleaned = "".join(out)
        # Remove trailing commas only outside strings
        out2: list[str] = []
        in_str2 = False
        esc2 = False
        n = len(cleaned)
        i = 0
        while i < n:
            ch = cleaned[i]
            if in_str2:
                out2.append(ch)
                if esc2:
                    esc2 = False
                elif ch == "\\":
                    esc2 = True
                elif ch == '"':
                    in_str2 = False
                i += 1
                continue

            if ch == '"':
                in_str2 = True
                out2.append(ch)
                i += 1
                continue

            if ch == ",":
                j = i + 1
                while j < n and cleaned[j] in " \t\r\n":
                    j += 1
                if j < n and cleaned[j] in "}]":
                    i += 1
                    continue
            out2.append(ch)
            i += 1

        return "".join(out2)

    @classmethod
    def _strip_markdown_fences(cls, response: str) -> str:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
            return text.rsplit("```", 1)[0].strip()

        start_brace = text.find("{")
        start_bracket = text.find("[")
        if start_bracket != -1 and (start_brace == -1 or start_bracket < start_brace):
            return text
        fence_start = text.find("```")
        if fence_start != -1 and (start_brace == -1 or fence_start < start_brace):
            fenced_body = text[fence_start + 3 :]
            if "\n" in fenced_body:
                fenced_body = fenced_body.split("\n", 1)[1]
            return fenced_body.rsplit("```", 1)[0].strip()
        return text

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

        # Remove Markdown code fences if present (including brief prose preamble).
        response = self._strip_markdown_fences(response)

        # Parse the JSON object.
        try:
            result = json.loads(response)

        except json.JSONDecodeError:
            # Handle extra text before/after the single root JSON object without
            # scanning into nested child objects if the root object is broken.
            stripped = response.lstrip()
            if stripped.startswith("["):
                raise ValueError(
                    "Qwen response must be a JSON object."
                )

            start_index = response.find("{")
            if start_index == -1:
                raise ValueError(
                    f"Qwen did not return valid JSON: {response}"
                )

            candidate = response[start_index:]
            decoder = json.JSONDecoder()
            try:
                result, _ = decoder.raw_decode(candidate)
            except json.JSONDecodeError as exc:
                sanitized = self._sanitize_complete_json_text(candidate)
                try:
                    result, _ = decoder.raw_decode(sanitized)
                except json.JSONDecodeError as exc2:
                    raise ValueError(
                        f"Qwen did not return valid JSON (incomplete or malformed root object): {response}"
                    ) from (exc2 or exc)

        if not isinstance(result, dict):
            raise ValueError(
                "Qwen response must be a JSON object."
            )

        return result
