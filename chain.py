"""Pipeline LCEL validado para extracción de entidades técnicas (Pre-entrega 2)."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import anthropic
import openai
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import SecretStr, ValidationError

from clients import openai_supports_custom_temperature
from manager import AsyncLLMManager
from schemas import ModelConfig, TechnicalEntityExtraction

logger = logging.getLogger(__name__)

DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.0

INCOMPLETE_FINISH_REASONS: frozenset[str] = frozenset(
    {
        "length",
        "max_tokens",
        "max_output_tokens",
        "incomplete",
        "content_filter",
        "refusal",
        "model_context_window_exceeded",
    }
)

DEFAULT_FORMAT_INSTRUCTIONS = (
    "Devuelve únicamente la estructura solicitada con estos campos:\n"
    "- tecnologias: lista no vacía de tecnologías, lenguajes, frameworks, bases de datos, "
    "servicios cloud o herramientas explícitamente mencionadas en el texto (sin inventar).\n"
    "- nivel_de_criticidad: uno de 'baja', 'media' o 'alta'. Usa 'alta' ante caídas, pérdida "
    "de datos, cuellos de botella severos, fallos de seguridad o indisponibilidad; 'media' "
    "ante degradación parcial, warnings recurrentes o deuda técnica relevante; 'baja' ante "
    "consultas informativas, mejoras menores o descripciones sin incidente operativo.\n"
    "- resumen_tecnico: resumen claro y conciso (1 a 3 oraciones) centrado en la arquitectura, "
    "incidente o comportamiento técnico descrito."
)

@dataclass
class _AttemptState:
    attempt: int = 0
    max_attempts: int = DEFAULT_MAX_RETRIES + 1


_attempt_state: ContextVar[_AttemptState | None] = ContextVar(
    "extraction_attempt_state",
    default=None,
)


class PipelineOutputError(ValueError):
    """Error base cuando la salida estructurada del LLM es inválida o incompleta."""


class IncompleteOutputError(PipelineOutputError):
    """La respuesta del LLM se cortó por límite de tokens, filtro o rechazo."""


class MalformedOutputError(PipelineOutputError):
    """La respuesta del LLM no pudo parsearse como el JSON/esquema esperado."""


_OPTIONAL_OPENAI_ERRORS: tuple[type[BaseException], ...] = (
    (openai.LengthFinishReasonError,)
    if hasattr(openai, "LengthFinishReasonError")
    else ()
)

RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    IncompleteOutputError,
    MalformedOutputError,
    ValidationError,
    OutputParserException,
    json.JSONDecodeError,
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
    anthropic.RateLimitError,
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,
    TimeoutError,
    OSError,
    *_OPTIONAL_OPENAI_ERRORS,
)


def _format_attempt_prefix() -> str:
    state = _attempt_state.get()
    if state is not None and state.attempt > 0:
        return f"[Intento {state.attempt}/{state.max_attempts}]"
    return "[Validación]"


class _AttemptLoggingCallback(AsyncCallbackHandler):
    """Callback asíncrono para registrar cada intento del pipeline y errores de validación."""

    def __init__(self, state: _AttemptState) -> None:
        super().__init__()
        self._state = state
        self._root_run_id: UUID | None = None

    async def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        # La cadena interna (`base_chain`) se ejecuta una vez por intento dentro de `.with_retry()`.
        if parent_run_id is None:
            self._root_run_id = run_id
            return
        if parent_run_id == self._root_run_id:
            self._state.attempt += 1
            if self._state.attempt > 1:
                logger.warning(
                    "[Intento %d/%d] Reintentando ejecución de la cadena LCEL...",
                    self._state.attempt,
                    self._state.max_attempts,
                )
            else:
                logger.info(
                    "[Intento %d/%d] Ejecutando cadena LCEL de extracción...",
                    self._state.attempt,
                    self._state.max_attempts,
                )

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        logger.warning(
            "%s Error durante la llamada al LLM (%s): %s",
            _format_attempt_prefix(),
            type(error).__name__,
            error,
        )


def _normalize_config(config: ModelConfig | dict[str, Any] | None) -> ModelConfig:
    """Valida la configuración del modelo reutilizando `ModelConfig` de Módulo 1."""
    if config is None:
        return ModelConfig(
            temperature=DEFAULT_TEMPERATURE,
            max_tokens=DEFAULT_MAX_TOKENS,
        )
    if isinstance(config, ModelConfig):
        return config
    return ModelConfig.model_validate(config)


def create_chat_model(
    provider: str | None = None,
    config: ModelConfig | dict[str, Any] | None = None,
    *,
    timeout: float = 30.0,
) -> BaseChatModel:
    """Crea `ChatOpenAI` o `ChatAnthropic` reutilizando la resolución de `LLM_PROVIDER`."""
    resolved_provider = AsyncLLMManager.resolve_provider(provider)
    cfg = _normalize_config(config)

    if resolved_provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "Falta 'OPENAI_API_KEY'. Configúrala en tu archivo .env para usar OpenAI."
            )
        model_name = cfg.model or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        if openai_supports_custom_temperature(model_name):
            logger.info(
                "Configurando ChatOpenAI (modelo=%s, temperature=%s, max_completion_tokens=%d).",
                model_name,
                cfg.temperature,
                cfg.max_tokens,
            )
            return ChatOpenAI(
                api_key=SecretStr(api_key),
                model=model_name,
                temperature=cfg.temperature,
                max_completion_tokens=cfg.max_tokens,
                timeout=timeout,
                max_retries=0,
            )
        logger.info(
            "Configurando ChatOpenAI (modelo=%s, max_completion_tokens=%d; temperature omitida por compatibilidad).",
            model_name,
            cfg.max_tokens,
        )
        # Modelos recientes de OpenAI (p. ej. gpt-6-luna) rechazan temperature != 1 (HTTP 400).
        return ChatOpenAI(
            api_key=SecretStr(api_key),
            model=model_name,
            max_completion_tokens=cfg.max_tokens,
            timeout=timeout,
            max_retries=0,
        )

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "Falta 'ANTHROPIC_API_KEY'. Configúrala en tu archivo .env para usar Anthropic."
        )
    model_name = cfg.model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL
    logger.info(
        "Configurando ChatAnthropic (modelo=%s, max_tokens=%d; temperature omitida por compatibilidad).",
        model_name,
        cfg.max_tokens,
    )
    # Modelos actuales de Anthropic (p. ej. claude-haiku-5-5) rechazan `temperature` (HTTP 400).
    return ChatAnthropic(  # type: ignore[call-arg]
        api_key=SecretStr(api_key),
        model_name=model_name,
        max_tokens=cfg.max_tokens,
        timeout=timeout,
        max_retries=0,
    )


def build_prompt_template(format_instructions: str | None = None) -> ChatPromptTemplate:
    """Construye un `ChatPromptTemplate` modular con variables `{format_instructions}` y `{text}`."""
    template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "Eres un ingeniero de software senior especializado en analizar logs de error "
                    "y descripciones de arquitectura para extraer entidades técnicas estructuradas.\n"
                    "No inventes tecnologías ni hechos que no estén respaldados por el texto.\n"
                    "Instrucciones de formato:\n{format_instructions}"
                ),
            ),
            (
                "human",
                "Analiza el siguiente texto técnico y extrae la información requerida:\n\n{text}",
            ),
        ]
    )
    resolved_instructions = (
        format_instructions if format_instructions is not None else DEFAULT_FORMAT_INSTRUCTIONS
    )
    return template.partial(format_instructions=resolved_instructions)


def _extract_finish_reason(raw_message: Any) -> str | None:
    """Obtiene el motivo de finalización de OpenAI o Anthropic desde el mensaje crudo."""
    if raw_message is None:
        return None

    additional_kwargs = getattr(raw_message, "additional_kwargs", None)
    if isinstance(additional_kwargs, Mapping) and additional_kwargs.get("refusal"):
        return "refusal"

    metadata = getattr(raw_message, "response_metadata", None)
    if not isinstance(metadata, Mapping):
        return None

    for key in ("finish_reason", "stop_reason"):
        reason = metadata.get(key)
        if isinstance(reason, str) and reason.strip():
            return reason.strip().lower()

    status = metadata.get("status")
    if isinstance(status, str) and status.strip().lower() == "incomplete":
        incomplete_details = metadata.get("incomplete_details")
        if isinstance(incomplete_details, Mapping):
            detail_reason = incomplete_details.get("reason")
            if isinstance(detail_reason, str) and detail_reason.strip():
                return detail_reason.strip().lower()
        return "incomplete"

    return None


def _validate_structured_response(result: Any) -> TechnicalEntityExtraction:
    """Inspecciona `finish_reason`, errores de parseo y valida el contrato Pydantic."""
    prefix = _format_attempt_prefix()

    if isinstance(result, TechnicalEntityExtraction):
        logger.info(
            "%s Validación Pydantic exitosa (%d tecnologías, criticidad=%s).",
            prefix,
            len(result.tecnologias),
            result.nivel_de_criticidad.value,
        )
        return result

    if isinstance(result, Mapping) and any(
        key in result for key in ("raw", "parsed", "parsing_error")
    ):
        raw_message = result.get("raw")
        finish_reason = _extract_finish_reason(raw_message)
        logger.debug("%s finish_reason detectado: %r.", prefix, finish_reason)

        # Detectar truncamiento o rechazo antes de intentar transformar `parsed`.
        if finish_reason in INCOMPLETE_FINISH_REASONS:
            message = (
                f"Respuesta incompleta o bloqueada por el modelo "
                f"(finish_reason='{finish_reason}')."
            )
            logger.warning("%s %s", prefix, message)
            raise IncompleteOutputError(message)

        parsing_error = result.get("parsing_error")
        if parsing_error is not None:
            logger.warning(
                "%s Fallo al parsear/validar la salida estructurada (%s): %s",
                prefix,
                type(parsing_error).__name__,
                parsing_error,
            )
            if isinstance(parsing_error, ValidationError):
                raise parsing_error
            raise MalformedOutputError(
                f"Error al parsear la salida estructurada: {parsing_error}"
            ) from parsing_error

        parsed = result.get("parsed")
        if parsed is None:
            message = "El modelo no devolvió un objeto estructurado válido."
            logger.warning("%s %s", prefix, message)
            raise MalformedOutputError(message)

        try:
            validated = (
                parsed
                if isinstance(parsed, TechnicalEntityExtraction)
                else TechnicalEntityExtraction.model_validate(parsed)
            )
        except ValidationError as exc:
            logger.warning(
                "%s Error de validación Pydantic sobre el objeto recibido: %s",
                prefix,
                exc,
            )
            raise

        logger.info(
            "%s Validación Pydantic exitosa (%d tecnologías, criticidad=%s, finish_reason=%s).",
            prefix,
            len(validated.tecnologias),
            validated.nivel_de_criticidad.value,
            finish_reason or "desconocido",
        )
        return validated

    message = (
        f"Formato de respuesta inesperado en el pipeline: se recibió {type(result).__name__}."
    )
    logger.warning("%s %s", prefix, message)
    raise MalformedOutputError(message)


def build_extraction_chain(
    model: BaseChatModel | None = None,
    *,
    provider: str | None = None,
    config: ModelConfig | dict[str, Any] | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    wait_exponential_jitter: bool = True,
    format_instructions: str | None = None,
) -> Runnable[dict[str, Any], TechnicalEntityExtraction]:
    """Ensambla la cadena LCEL `prompt | model.with_structured_output(...)` con `.with_retry()`."""
    if max_retries < 0:
        raise ValueError("'max_retries' debe ser mayor o igual que 0.")

    prompt = build_prompt_template(format_instructions=format_instructions)
    chat_model = (
        model
        if model is not None
        else create_chat_model(provider=provider, config=config)
    )
    structured_model = chat_model.with_structured_output(
        TechnicalEntityExtraction,
        include_raw=True,
    )
    base_chain: Runnable[dict[str, Any], TechnicalEntityExtraction] = (
        prompt
        | structured_model
        | RunnableLambda(_validate_structured_response)
    )
    return base_chain.with_retry(
        retry_if_exception_type=RETRYABLE_EXCEPTIONS,
        wait_exponential_jitter=wait_exponential_jitter,
        stop_after_attempt=max_retries + 1,
    )


async def process_text(
    text: str,
    *,
    provider: str | None = None,
    config: ModelConfig | dict[str, Any] | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    format_instructions: str | None = None,
    chain: Runnable[dict[str, Any], TechnicalEntityExtraction] | None = None,
) -> TechnicalEntityExtraction:
    """Procesa un texto técnico de forma asíncrona y devuelve un `TechnicalEntityExtraction` validado."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("El texto de entrada no puede estar vacío ni contener solo espacios.")
    if max_retries < 0:
        raise ValueError("'max_retries' debe ser mayor o igual que 0.")

    max_attempts = max_retries + 1
    active_chain = (
        chain
        if chain is not None
        else build_extraction_chain(
            provider=provider,
            config=config,
            max_retries=max_retries,
            format_instructions=format_instructions,
        )
    )

    state = _AttemptState(attempt=0, max_attempts=max_attempts)
    state_token = _attempt_state.set(state)
    callback = _AttemptLoggingCallback(state=state)
    run_config: RunnableConfig = {"callbacks": [callback]}
    start = time.perf_counter()

    logger.info(
        "Iniciando procesamiento de texto (%d caracteres, max_intentos=%d).",
        len(text.strip()),
        max_attempts,
    )

    try:
        result = await active_chain.ainvoke({"text": text.strip()}, config=run_config)
        elapsed = time.perf_counter() - start
        logger.info(
            "Extracción completada en %.2fs (tecnologias=%s, criticidad=%s).",
            elapsed,
            result.tecnologias,
            result.nivel_de_criticidad.value,
        )
        return result
    except Exception as exc:
        elapsed = time.perf_counter() - start
        logger.error(
            "Falló la extracción tras %.2fs (%s): %s",
            elapsed,
            type(exc).__name__,
            exc,
        )
        raise
    finally:
        _attempt_state.reset(state_token)
