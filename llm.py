"""Model-agnostic interface for text generation through Ollama.

Engines import :func:`generate` from this module.  They do not import the
Ollama package or know which installed model is selected.  The default model
can be selected once through ``SOCQUERY_MODEL`` or ``set_default_model``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import os
import re
from typing import Any, Mapping

import ollama


# These are the only project-wide generation defaults.  An installed Ollama
# model name is intentionally not restricted: gemma, qwen, phi, mistral, and
# future instruction models all use the same interface.

DEFAULT_QWEN_MODEL = "qwen3.5:4b"
DEFAULT_GEMMA_MODEL = "gemma:latest"

DEFAULT_MODEL = os.getenv(
    "SOCQUERY_MODEL",
    DEFAULT_QWEN_MODEL
)

DEFAULT_EMBEDDING_MODEL = os.getenv(
    "SOCQUERY_EMBEDDING_MODEL",
    "qwen3-embedding:0.6b",
)


DEFAULT_OLLAMA_HOST = os.getenv("SOCQUERY_OLLAMA_HOST") or None


def _load_default_generation_options() -> dict[str, Any]:
    """Load optional defaults without changing Ollama's historical defaults."""

    options: dict[str, Any] = {}
    temperature = os.getenv("SOCQUERY_TEMPERATURE")
    if temperature:
        try:
            options["temperature"] = float(temperature)
        except ValueError as exc:
            raise ValueError(
                "SOCQUERY_TEMPERATURE must be a numeric value."
            ) from exc
    return options


DEFAULT_GENERATION_OPTIONS = _load_default_generation_options()
_THINK_MARKUP_RE = re.compile(
    r"<think>.*?</think>|<thinking>.*?</thinking>",
    flags=re.DOTALL | re.IGNORECASE,
)


def _strip_think_markup(text: str) -> str:
    cleaned = _THINK_MARKUP_RE.sub("", text)
    return cleaned.strip()

_USAGE_COUNTERS = {
    "generation_calls": 0,
    "embedding_calls": 0,
    "eval_tokens": 0,
    "prompt_tokens": 0,
}


def reset_usage_counters() -> None:
    for key in _USAGE_COUNTERS:
        _USAGE_COUNTERS[key] = 0


def get_usage_counters() -> dict[str, int]:
    return dict(_USAGE_COUNTERS)


def _record_generation_usage(response: Any) -> None:
    _USAGE_COUNTERS["generation_calls"] += 1
    if isinstance(response, Mapping):
        _USAGE_COUNTERS["eval_tokens"] += int(response.get("eval_count") or 0)
        _USAGE_COUNTERS["prompt_tokens"] += int(response.get("prompt_eval_count") or 0)
        return
    _USAGE_COUNTERS["eval_tokens"] += int(getattr(response, "eval_count", 0) or 0)
    _USAGE_COUNTERS["prompt_tokens"] += int(getattr(response, "prompt_eval_count", 0) or 0)


def _record_embedding_usage(response: Any, input_count: int) -> None:
    _USAGE_COUNTERS["embedding_calls"] += max(1, input_count)


class LLMGenerationError(RuntimeError):
    """Raised when Ollama cannot produce a usable text response."""


class LLMEmbeddingError(RuntimeError):
    """Raised when Ollama cannot produce a usable embedding vector."""


def _is_response_stream(value: Any) -> bool:
    if value is None or isinstance(value, (str, bytes, Mapping)):
        return False
    if hasattr(value, "message"):
        return False
    return hasattr(value, "__iter__")


@dataclass(frozen=True)
class LLMSettings:
    """Central configuration used for all Ollama generations.

    ``model`` is an Ollama model identifier, for example ``"gemma"`` or
    ``"qwen2.5:7b"``.  ``options`` is passed unchanged to Ollama and can be
    overridden per request without changing the global defaults.
    """

    model: str = DEFAULT_MODEL
    host: str | None = DEFAULT_OLLAMA_HOST
    options: Mapping[str, Any] = field(
        default_factory=lambda: dict(DEFAULT_GENERATION_OPTIONS)
    )


class OllamaLLM:
    """Centralized Ollama adapter.

    A future API-backed adapter can provide the same ``generate`` method, so
    application engines remain independent from the provider implementation.
    """

    def __init__(
        self,
        settings: LLMSettings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or LLMSettings()
        self._client = client or self._create_client(self.settings.host)

    @staticmethod
    def _create_client(host: str | None) -> Any:
        return ollama.Client(host=host) if host else ollama

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> str:
        """Generate text from one Ollama instruction model.

        ``model`` is an optional per-request override.  ``system`` is optional
        because the existing prompts already contain their own instructions.
        ``options`` supplements centralized defaults for this request only.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        selected_model = (model or self.settings.model).strip()
        if not selected_model:
            raise ValueError("an Ollama model must be configured")

        messages, generation_options = self._prepare_chat(prompt, system, options)

        try:
            response = self._invoke_chat(
                selected_model,
                messages,
                generation_options,
                stream=False,
            )
            _record_generation_usage(response)
            content = self._extract_content(response)
        except LLMGenerationError:
            raise
        except Exception as exc:
            raise LLMGenerationError(
                f"Ollama generation failed for model '{selected_model}': {exc}"
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMGenerationError(
                f"Ollama returned an empty response for model '{selected_model}'."
            )

        return content

    def generate_stream(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        options: Mapping[str, Any] | None = None,
    ):
        """Yield visible token text as the model produces it."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        selected_model = (model or self.settings.model).strip()
        if not selected_model:
            raise ValueError("an Ollama model must be configured")

        messages, generation_options = self._prepare_chat(prompt, system, options)

        try:
            response = self._invoke_chat(
                selected_model,
                messages,
                generation_options,
                stream=True,
            )
        except Exception as exc:
            raise LLMGenerationError(
                f"Ollama generation failed for model '{selected_model}': {exc}"
            ) from exc

        chunks = response if _is_response_stream(response) else [response]
        assembled: list[str] = []
        last_chunk = None
        try:
            for chunk in chunks:
                last_chunk = chunk
                piece = self._stream_piece(chunk)
                if piece:
                    assembled.append(piece)
                    yield piece
        except LLMGenerationError:
            raise
        except Exception as exc:
            raise LLMGenerationError(
                f"Ollama generation failed for model '{selected_model}': {exc}"
            ) from exc

        if last_chunk is not None:
            _record_generation_usage(last_chunk)

        if not "".join(assembled).strip():
            raise LLMGenerationError(
                f"Ollama returned an empty response for model '{selected_model}'."
            )

    def _prepare_chat(
        self,
        prompt: str,
        system: str | None,
        options: Mapping[str, Any] | None,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        generation_options = dict(self.settings.options)
        if options:
            generation_options.update(options)
        return messages, generation_options

    def _invoke_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        generation_options: Mapping[str, Any],
        *,
        stream: bool,
    ):
        kwargs = {
            "model": model,
            "messages": messages,
            "options": generation_options or None,
            "stream": stream,
        }
        try:
            return self._client.chat(**kwargs, think=False)
        except TypeError:
            return self._client.chat(**kwargs)

    @staticmethod
    def _stream_piece(chunk: Any) -> str:
        message = getattr(chunk, "message", None)
        if message is None and isinstance(chunk, Mapping):
            message = chunk.get("message")
        if message is None:
            return ""
        if isinstance(message, Mapping):
            content = message.get("content")
            thinking = message.get("thinking")
        else:
            content = getattr(message, "content", None)
            thinking = getattr(message, "thinking", None)
        text = str(content or "")
        if text:
            return text
        return str(thinking or "")

    @staticmethod
    def _message_text(message: Any) -> str:
        """Visible model text. Thinking models often leave ``content`` empty."""

        if message is None:
            return ""
        if isinstance(message, Mapping):
            content = message.get("content")
            thinking = message.get("thinking")
        else:
            content = getattr(message, "content", None)
            thinking = getattr(message, "thinking", None)

        text = str(content or "").strip()
        if text:
            text = _strip_think_markup(text)
            if text:
                return text
        return str(thinking or "").strip()

    @classmethod
    def _extract_content(cls, response: Any) -> Any:
        """Support both Ollama response objects and mapping-shaped test doubles."""

        message = getattr(response, "message", None)
        if message is not None:
            return cls._message_text(message)

        if isinstance(response, Mapping):
            return cls._message_text(response.get("message"))

        raise LLMGenerationError("Ollama returned a response without message content.")

    def embed(
        self,
        input: str | list[str],
        *,
        model: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> list[list[float]]:
        """Return embedding vectors for one or more text inputs."""

        if isinstance(input, str):
            texts = [input]
        else:
            texts = list(input)

        if not texts:
            raise ValueError("embed input must contain at least one text")

        cleaned = []
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"embed input item {index} must be a non-empty string")
            cleaned.append(text.strip())

        selected_model = (model or get_default_embedding_model()).strip()
        if not selected_model:
            raise ValueError("an Ollama embedding model must be configured")

        generation_options = dict(self.settings.options)
        if options:
            generation_options.update(options)

        try:
            response = self._client.embed(
                model=selected_model,
                input=cleaned if len(cleaned) > 1 else cleaned[0],
                options=generation_options or None,
            )
            _record_embedding_usage(response, len(cleaned))
            embeddings = self._extract_embeddings(response)
        except LLMEmbeddingError:
            raise
        except Exception as exc:
            raise LLMEmbeddingError(
                f"Ollama embedding failed for model '{selected_model}': {exc}"
            ) from exc

        if len(embeddings) != len(cleaned):
            raise LLMEmbeddingError(
                f"Ollama returned {len(embeddings)} embeddings for {len(cleaned)} inputs."
            )

        for index, vector in enumerate(embeddings):
            self._validate_embedding_vector(vector, selected_model, index)

        return embeddings

    @staticmethod
    def _extract_embeddings(response: Any) -> list[list[float]]:
        """Support Ollama embed responses and mapping-shaped test doubles."""

        embeddings = getattr(response, "embeddings", None)
        if embeddings is None and isinstance(response, Mapping):
            embeddings = response.get("embeddings")

        if embeddings is None:
            single = getattr(response, "embedding", None)
            if single is None and isinstance(response, Mapping):
                single = response.get("embedding")
            if single is not None:
                return [list(single)]
            raise LLMEmbeddingError("Ollama returned a response without embeddings.")

        return [list(vector) for vector in embeddings]

    @staticmethod
    def _validate_embedding_vector(vector: Any, model: str, index: int) -> None:
        if not isinstance(vector, (list, tuple)) or not vector:
            raise LLMEmbeddingError(
                f"Ollama returned an empty embedding vector for model '{model}' "
                f"at index {index}."
            )
        if not all(isinstance(value, (int, float)) for value in vector):
            raise LLMEmbeddingError(
                f"Ollama returned a non-numeric embedding vector for model '{model}' "
                f"at index {index}."
            )


_default_llm = OllamaLLM()
_default_embedding_model = DEFAULT_EMBEDDING_MODEL


def generate(
    prompt: str,
    *,
    model: str | None = None,
    system: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> str:
    """Generate text using SocraQuery's configured default Ollama model.

    All engines should use this function.  Pass ``model=`` only when an
    engine or benchmark intentionally needs a per-request model override.
    """

    return _default_llm.generate(
        prompt,
        model=model,
        system=system,
        options=options,
    )


def generate_stream(
    prompt: str,
    *,
    model: str | None = None,
    system: str | None = None,
    options: Mapping[str, Any] | None = None,
):
    """Stream generated text using SocraQuery's configured default Ollama model."""

    yield from _default_llm.generate_stream(
        prompt,
        model=model,
        system=system,
        options=options,
    )


def get_default_model() -> str:
    """Return the model currently selected for calls to :func:`generate`."""

    return _default_llm.settings.model


def set_default_model(model: str) -> None:
    """Select the default Ollama model for subsequent ``generate`` calls."""

    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty Ollama model name")

    global _default_llm
    _default_llm = OllamaLLM(
        settings=replace(_default_llm.settings, model=model.strip())
    )


def embed(
    input: str | list[str],
    *,
    model: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> list[list[float]]:
    """Embed text using SocraQuery's configured default Ollama embedding model."""

    return _default_llm.embed(input, model=model, options=options)


def get_default_embedding_model() -> str:
    """Return the model currently selected for calls to :func:`embed`."""

    return _default_embedding_model


def set_default_embedding_model(model: str) -> None:
    """Select the default Ollama embedding model for subsequent ``embed`` calls."""

    global _default_embedding_model
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty Ollama model name")
    _default_embedding_model = model.strip()


def configure_llm(
    *,
    model: str | None = None,
    host: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> None:
    """Replace centralized defaults for subsequent generations.

    This is useful to configure a benchmark run without changing engine code.
    Passing ``options`` replaces the central option mapping; per-call options
    still override it for a single request.
    """

    global _default_llm
    current = _default_llm.settings
    selected_model = current.model if model is None else model.strip()
    if not selected_model:
        raise ValueError("model must be a non-empty Ollama model name")

    settings = LLMSettings(
        model=selected_model,
        host=current.host if host is None else host,
        options=dict(current.options) if options is None else dict(options),
    )
    _default_llm = OllamaLLM(settings=settings)
