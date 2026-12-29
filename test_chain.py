"""Pruebas unitarias y de estrés asíncronas para el pipeline LCEL (Pre-entrega 2)."""

from __future__ import annotations

import ast
import json
import os
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import anthropic
import httpx2
import openai
from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from chain import (
    IncompleteOutputError,
    build_extraction_chain,
    build_prompt_template,
    create_chat_model,
    process_text,
)
from schemas import CriticalityLevel, ModelConfig, TechnicalEntityExtraction

PROJECT_ROOT = Path(__file__).resolve().parent


def _make_httpx_response(
    status_code: int,
    url: str = "https://api.example.com/v1/test",
) -> httpx2.Response:
    request = httpx2.Request("POST", url)
    return httpx2.Response(status_code=status_code, request=request)


def _sample_extraction() -> TechnicalEntityExtraction:
    return TechnicalEntityExtraction(
        tecnologias=["FastAPI", "Redis", "PostgreSQL"],
        nivel_de_criticidad=CriticalityLevel.ALTA,
        resumen_tecnico=(
            "API con caché en Redis y persistencia en PostgreSQL; "
            "cuello de botella en conexiones concurrentes."
        ),
    )


class _FakeStructuredChatModel:
    """Modelo de chat simulado cuyo `with_structured_output` devuelve respuestas en secuencia."""

    def __init__(self, responses: Sequence[Any]) -> None:
        self._responses = list(responses)
        self.calls: int = 0
        self.structured_kwargs: dict[str, Any] = {}

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> RunnableLambda[Any, Any]:
        self.structured_kwargs = {"schema": schema, **kwargs}

        def _invoke(_prompt_value: Any) -> Any:
            idx = self.calls
            self.calls += 1
            item = self._responses[min(idx, len(self._responses) - 1)]
            if isinstance(item, BaseException):
                raise item
            return item

        return RunnableLambda(_invoke)


class TestTechnicalEntityExtraction(unittest.TestCase):
    """Validación del contrato Pydantic `TechnicalEntityExtraction`."""

    def test_valid_instance_and_json_serialization(self) -> None:
        item = _sample_extraction()
        dumped = item.model_dump(mode="json")
        self.assertEqual(
            dumped,
            {
                "tecnologias": ["FastAPI", "Redis", "PostgreSQL"],
                "nivel_de_criticidad": "alta",
                "resumen_tecnico": (
                    "API con caché en Redis y persistencia en PostgreSQL; "
                    "cuello de botella en conexiones concurrentes."
                ),
            },
        )

    def test_deduplicates_and_strips_technologies(self) -> None:
        item = TechnicalEntityExtraction(
            tecnologias=["  FastAPI ", "redis", "REDIS", "PostgreSQL", "fastapi"],
            nivel_de_criticidad="  ALTA  ",  # type: ignore[arg-type]
            resumen_tecnico="  Arquitectura con caché y base relacional.  ",
        )
        self.assertEqual(item.tecnologias, ["FastAPI", "redis", "PostgreSQL"])
        self.assertIs(item.nivel_de_criticidad, CriticalityLevel.ALTA)
        self.assertEqual(item.resumen_tecnico, "Arquitectura con caché y base relacional.")

    def test_rejects_empty_or_blank_technologies(self) -> None:
        for invalid_techs in ([], [""], ["   ", "\t"], ["Redis", "   "]):
            with self.assertRaises(ValidationError):
                TechnicalEntityExtraction(
                    tecnologias=invalid_techs,
                    nivel_de_criticidad=CriticalityLevel.MEDIA,
                    resumen_tecnico="Resumen técnico suficientemente largo.",
                )

    def test_rejects_invalid_criticality_short_summary_and_extra_fields(self) -> None:
        with self.assertRaises(ValidationError):
            TechnicalEntityExtraction(
                tecnologias=["Python"],
                nivel_de_criticidad="critica",  # type: ignore[arg-type]
                resumen_tecnico="Resumen técnico suficientemente largo.",
            )

        with self.assertRaises(ValidationError):
            TechnicalEntityExtraction(
                tecnologias=["Python"],
                nivel_de_criticidad="",  # type: ignore[arg-type]
                resumen_tecnico="Resumen técnico suficientemente largo.",
            )

        for bad_summary in ("", "   ", "Corto"):
            with self.assertRaises(ValidationError):
                TechnicalEntityExtraction(
                    tecnologias=["Python"],
                    nivel_de_criticidad=CriticalityLevel.BAJA,
                    resumen_tecnico=bad_summary,
                )

        with self.assertRaises(ValidationError):
            TechnicalEntityExtraction(
                tecnologias=["Python"],
                nivel_de_criticidad=CriticalityLevel.BAJA,
                resumen_tecnico="Resumen técnico suficientemente largo.",
                campo_extra="no permitido",  # type: ignore[call-arg]
            )


class TestPromptTemplate(unittest.TestCase):
    """Pruebas de modularidad del `ChatPromptTemplate`."""

    def test_default_partial_instructions_and_text_variable(self) -> None:
        prompt = build_prompt_template()
        messages = prompt.format_messages(text="Fallo de conexión en PostgreSQL.")
        self.assertEqual(len(messages), 2)
        self.assertIn("tecnologias", messages[0].content)
        self.assertIn("nivel_de_criticidad", messages[0].content)
        self.assertIn("resumen_tecnico", messages[0].content)
        self.assertIn("Fallo de conexión en PostgreSQL.", messages[1].content)

    def test_custom_format_instructions_override(self) -> None:
        prompt = build_prompt_template(format_instructions="Instrucción personalizada.")
        messages = prompt.format_messages(text="Texto técnico.")
        self.assertIn("Instrucción personalizada.", messages[0].content)
        self.assertNotIn("servicios cloud", messages[0].content)


class TestChatModelFactory(unittest.TestCase):
    """Pruebas de `create_chat_model()` reutilizando `LLM_PROVIDER` de Módulo 1."""

    def test_creates_openai_model_with_expected_parameters(self) -> None:
        mock_openai = MagicMock()
        with (
            patch("manager.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "openai",
                    "OPENAI_API_KEY": "sk-test",
                    "OPENAI_MODEL": "gpt-6-luna",
                },
                clear=True,
            ),
            patch("chain.ChatOpenAI", return_value=mock_openai) as ctor_mock,
        ):
            model = create_chat_model(config=ModelConfig(temperature=0.2, max_tokens=800))

        self.assertIs(model, mock_openai)
        kwargs = ctor_mock.call_args.kwargs
        self.assertEqual(kwargs["model"], "gpt-6-luna")
        self.assertNotIn("temperature", kwargs)
        self.assertEqual(kwargs["max_completion_tokens"], 800)
        self.assertEqual(kwargs["max_retries"], 0)
        self.assertEqual(kwargs["api_key"].get_secret_value(), "sk-test")

    def test_creates_openai_model_with_temperature_for_supported_model(self) -> None:
        mock_openai = MagicMock()
        with (
            patch("manager.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "openai",
                    "OPENAI_API_KEY": "sk-test",
                    "OPENAI_MODEL": "gpt-4o-mini",
                },
                clear=True,
            ),
            patch("chain.ChatOpenAI", return_value=mock_openai) as ctor_mock,
        ):
            model = create_chat_model(config=ModelConfig(temperature=0.2, max_tokens=800))

        self.assertIs(model, mock_openai)
        kwargs = ctor_mock.call_args.kwargs
        self.assertEqual(kwargs["model"], "gpt-4o-mini")
        self.assertEqual(kwargs["temperature"], 0.2)
        self.assertEqual(kwargs["max_completion_tokens"], 800)
        self.assertEqual(kwargs["max_retries"], 0)
        self.assertEqual(kwargs["api_key"].get_secret_value(), "sk-test")

    def test_creates_anthropic_model_omitting_temperature(self) -> None:
        mock_anthropic = MagicMock()
        with (
            patch("manager.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "  AnThRoPiC ",
                    "ANTHROPIC_API_KEY": "sk-ant-test",
                    "ANTHROPIC_MODEL": "claude-haiku-5-5",
                },
                clear=True,
            ),
            patch("chain.ChatAnthropic", return_value=mock_anthropic) as ctor_mock,
        ):
            model = create_chat_model(config=ModelConfig(temperature=0.9, max_tokens=900))

        self.assertIs(model, mock_anthropic)
        kwargs = ctor_mock.call_args.kwargs
        self.assertEqual(kwargs["model_name"], "claude-haiku-5-5")
        self.assertEqual(kwargs["max_tokens"], 900)
        self.assertEqual(kwargs["max_retries"], 0)
        self.assertNotIn("temperature", kwargs)
        self.assertEqual(kwargs["api_key"].get_secret_value(), "sk-ant-test")

    def test_missing_or_invalid_provider_and_keys(self) -> None:
        with (
            patch("manager.load_dotenv"),
            patch.dict(os.environ, {}, clear=True),
            self.assertRaises(ValueError) as ctx_missing,
        ):
            create_chat_model()
        self.assertIn("LLM_PROVIDER", str(ctx_missing.exception))

        with (
            patch("manager.load_dotenv"),
            patch.dict(os.environ, {"LLM_PROVIDER": "cohere"}, clear=True),
            self.assertRaises(ValueError) as ctx_invalid,
        ):
            create_chat_model()
        self.assertIn("cohere", str(ctx_invalid.exception))

        with (
            patch("manager.load_dotenv"),
            patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=True),
            self.assertRaises(ValueError) as ctx_openai_key,
        ):
            create_chat_model()
        self.assertIn("OPENAI_API_KEY", str(ctx_openai_key.exception))

        with (
            patch("manager.load_dotenv"),
            patch.dict(os.environ, {"LLM_PROVIDER": "anthropic"}, clear=True),
            self.assertRaises(ValueError) as ctx_ant_key,
        ):
            create_chat_model()
        self.assertIn("ANTHROPIC_API_KEY", str(ctx_ant_key.exception))


class TestExtractionPipeline(unittest.IsolatedAsyncioTestCase):
    """Pruebas asíncronas de validación, `finish_reason`, reintentos y estrés."""

    async def test_happy_path_returns_validated_object_and_logs(self) -> None:
        expected = _sample_extraction()
        fake_model = _FakeStructuredChatModel(
            [
                {
                    "raw": AIMessage(content="ok", response_metadata={"finish_reason": "stop"}),
                    "parsed": expected,
                    "parsing_error": None,
                }
            ]
        )
        chain = build_extraction_chain(
            model=fake_model,  # type: ignore[arg-type]
            max_retries=1,
            wait_exponential_jitter=False,
        )

        with self.assertLogs("chain", level="INFO") as captured:
            result = await process_text(
                "API con FastAPI, Redis y PostgreSQL con cuello de botella.",
                chain=chain,
                max_retries=1,
            )

        self.assertEqual(result, expected)
        self.assertEqual(fake_model.calls, 1)
        self.assertEqual(fake_model.structured_kwargs["schema"], TechnicalEntityExtraction)
        self.assertTrue(fake_model.structured_kwargs["include_raw"])
        joined_logs = "\n".join(captured.output)
        self.assertIn("Validación Pydantic exitosa", joined_logs)
        self.assertIn("Extracción completada", joined_logs)

    async def test_openai_length_finish_reason_rejects_parsed_and_retries(self) -> None:
        expected = _sample_extraction()
        fake_model = _FakeStructuredChatModel(
            [
                {
                    "raw": AIMessage(content="...", response_metadata={"finish_reason": "length"}),
                    "parsed": expected,
                    "parsing_error": None,
                },
                {
                    "raw": AIMessage(content="ok", response_metadata={"finish_reason": "stop"}),
                    "parsed": expected,
                    "parsing_error": None,
                },
            ]
        )
        chain = build_extraction_chain(
            model=fake_model,  # type: ignore[arg-type]
            max_retries=1,
            wait_exponential_jitter=False,
        )

        with self.assertLogs("chain", level="INFO") as captured:
            result = await process_text("Texto técnico truncado.", chain=chain, max_retries=1)

        self.assertEqual(result, expected)
        self.assertEqual(fake_model.calls, 2)
        joined_logs = "\n".join(captured.output)
        self.assertIn("finish_reason='length'", joined_logs)
        self.assertIn("Reintentando", joined_logs)

    async def test_anthropic_max_tokens_stop_reason_retries_and_recovers(self) -> None:
        expected = _sample_extraction()
        fake_model = _FakeStructuredChatModel(
            [
                {
                    "raw": AIMessage(content="...", response_metadata={"stop_reason": "max_tokens"}),
                    "parsed": None,
                    "parsing_error": None,
                },
                {
                    "raw": AIMessage(content="ok", response_metadata={"stop_reason": "end_turn"}),
                    "parsed": expected,
                    "parsing_error": None,
                },
            ]
        )
        chain = build_extraction_chain(
            model=fake_model,  # type: ignore[arg-type]
            max_retries=1,
            wait_exponential_jitter=False,
        )
        result = await process_text("Texto técnico Anthropic.", chain=chain, max_retries=1)
        self.assertEqual(result, expected)
        self.assertEqual(fake_model.calls, 2)

    async def test_persistent_truncation_raises_incomplete_output_error(self) -> None:
        fake_model = _FakeStructuredChatModel(
            [
                {
                    "raw": AIMessage(content="...", response_metadata={"finish_reason": "length"}),
                    "parsed": _sample_extraction(),
                    "parsing_error": None,
                }
            ]
        )
        chain = build_extraction_chain(
            model=fake_model,  # type: ignore[arg-type]
            max_retries=2,
            wait_exponential_jitter=False,
        )
        with self.assertLogs("chain", level="WARNING"), self.assertRaises(IncompleteOutputError):
            await process_text("Texto muy largo.", chain=chain, max_retries=2)
        self.assertEqual(fake_model.calls, 3)

    async def test_refusal_raises_incomplete_output_error(self) -> None:
        for raw_msg in (
            AIMessage(content="", additional_kwargs={"refusal": "No puedo responder."}),
            AIMessage(content="", response_metadata={"stop_reason": "refusal"}),
        ):
            fake_model = _FakeStructuredChatModel(
                [{"raw": raw_msg, "parsed": None, "parsing_error": None}]
            )
            chain = build_extraction_chain(
                model=fake_model,  # type: ignore[arg-type]
                max_retries=0,
                wait_exponential_jitter=False,
            )
            with self.assertRaises(IncompleteOutputError):
                await process_text("Texto bloqueado.", chain=chain, max_retries=0)

    async def test_malformed_json_and_parser_errors_retry_and_recover(self) -> None:
        expected = _sample_extraction()
        for error in (
            OutputParserException("JSON inválido: llave sin cerrar"),
            json.JSONDecodeError("Expecting value", "{bad", 1),
        ):
            fake_model = _FakeStructuredChatModel(
                [
                    {
                        "raw": AIMessage(content="{bad", response_metadata={"finish_reason": "stop"}),
                        "parsed": None,
                        "parsing_error": error,
                    },
                    {
                        "raw": AIMessage(content="ok", response_metadata={"finish_reason": "stop"}),
                        "parsed": expected,
                        "parsing_error": None,
                    },
                ]
            )
            chain = build_extraction_chain(
                model=fake_model,  # type: ignore[arg-type]
                max_retries=1,
                wait_exponential_jitter=False,
            )
            with self.assertLogs("chain", level="WARNING") as captured:
                result = await process_text("Log malformado.", chain=chain, max_retries=1)
            self.assertEqual(result, expected)
            self.assertEqual(fake_model.calls, 2)
            self.assertIn("Fallo al parsear/validar", "\n".join(captured.output))

    async def test_validation_error_in_parsing_error_retries_and_recovers(self) -> None:
        expected = _sample_extraction()
        try:
            TechnicalEntityExtraction(
                tecnologias=[],
                nivel_de_criticidad=CriticalityLevel.BAJA,
                resumen_tecnico="No se detectaron tecnologías en el texto.",
            )
        except ValidationError as exc:
            validation_exc = exc
        else:  # pragma: no cover
            self.fail("Se esperaba ValidationError.")

        fake_model = _FakeStructuredChatModel(
            [
                {
                    "raw": AIMessage(content="{}", response_metadata={"finish_reason": "stop"}),
                    "parsed": None,
                    "parsing_error": validation_exc,
                },
                {
                    "raw": AIMessage(content="ok", response_metadata={"finish_reason": "stop"}),
                    "parsed": expected,
                    "parsing_error": None,
                },
            ]
        )
        chain = build_extraction_chain(
            model=fake_model,  # type: ignore[arg-type]
            max_retries=1,
            wait_exponential_jitter=False,
        )
        result = await process_text("Texto recuperable.", chain=chain, max_retries=1)
        self.assertEqual(result, expected)
        self.assertEqual(fake_model.calls, 2)

    async def test_stress_ambiguous_text_exhausts_retries_and_raises_validation_error(self) -> None:
        fake_model = _FakeStructuredChatModel(
            [
                {
                    "raw": AIMessage(content="{}", response_metadata={"finish_reason": "stop"}),
                    "parsed": {
                        "tecnologias": [],
                        "nivel_de_criticidad": "baja",
                        "resumen_tecnico": "El texto es ambiguo y no menciona tecnologías.",
                    },
                    "parsing_error": None,
                }
            ]
        )
        chain = build_extraction_chain(
            model=fake_model,  # type: ignore[arg-type]
            max_retries=2,
            wait_exponential_jitter=False,
        )
        with self.assertLogs("chain", level="WARNING"), self.assertRaises(ValidationError):
            await process_text(
                "Ayer comentaron que algo va lento pero nadie dijo qué tecnología.",
                chain=chain,
                max_retries=2,
            )
        self.assertEqual(fake_model.calls, 3)

    async def test_authentication_errors_do_not_retry(self) -> None:
        for auth_err in (
            openai.AuthenticationError(
                "Invalid OpenAI key",
                response=_make_httpx_response(401),
                body=None,
            ),
            anthropic.AuthenticationError(
                "Invalid Anthropic key",
                response=_make_httpx_response(401),
                body=None,
            ),
        ):
            fake_model = _FakeStructuredChatModel([auth_err])
            chain = build_extraction_chain(
                model=fake_model,  # type: ignore[arg-type]
                max_retries=2,
                wait_exponential_jitter=False,
            )
            with self.assertRaises(type(auth_err)):
                await process_text("Texto técnico válido.", chain=chain, max_retries=2)
            self.assertEqual(fake_model.calls, 1)

    async def test_blank_input_raises_without_invoking_chain(self) -> None:
        fake_model = _FakeStructuredChatModel([])
        chain = build_extraction_chain(
            model=fake_model,  # type: ignore[arg-type]
            max_retries=1,
            wait_exponential_jitter=False,
        )
        with self.assertRaises(ValueError):
            await process_text("   \n\t  ", chain=chain)
        self.assertEqual(fake_model.calls, 0)

    def test_real_langchain_models_build_chain_smoke_test(self) -> None:
        openai_model = ChatOpenAI(
            api_key="sk-test",  # type: ignore[arg-type]
            model="gpt-6-luna",
            max_completion_tokens=1024,
            max_retries=0,
        )
        self.assertIsNone(openai_model.temperature)
        self.assertNotIn("temperature", openai_model._default_params)
        anthropic_model = ChatAnthropic(
            api_key="sk-ant-test",  # type: ignore[arg-type]
            model_name="claude-haiku-5-5",
            max_tokens=1024,
            max_retries=0,
        )
        openai_chain = build_extraction_chain(model=openai_model, max_retries=1)
        anthropic_chain = build_extraction_chain(model=anthropic_model, max_retries=1)
        self.assertTrue(hasattr(openai_chain, "ainvoke"))
        self.assertTrue(hasattr(anthropic_chain, "ainvoke"))


class TestPipelineCodeCompliance(unittest.TestCase):
    """Verifica mediante AST asincronía y uso de `ChatPromptTemplate` en Pre-entrega 2."""

    def test_no_blocking_calls_and_uses_chat_prompt_template(self) -> None:
        imported_chat_prompt_template = False

        for filename in ("chain.py", "run_pipeline.py"):
            source = (PROJECT_ROOT / filename).read_text(encoding="utf-8")
            tree = ast.parse(source, filename=filename)

            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if any(alias.name == "ChatPromptTemplate" for alias in node.names):
                        imported_chat_prompt_template = True
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "time"
                        and node.func.attr == "sleep"
                    ):
                        self.fail(f"Se encontró llamada bloqueante time.sleep en {filename}")
                    if node.func.attr == "invoke":
                        self.fail(f"Se encontró llamada síncrona .invoke() en {filename}")

        self.assertTrue(
            imported_chat_prompt_template,
            "Se esperaba importar y usar ChatPromptTemplate en chain.py.",
        )


if __name__ == "__main__":
    unittest.main()
