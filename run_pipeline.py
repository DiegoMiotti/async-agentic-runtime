"""Mini-script asíncrono de demostración y prueba de estrés para Pre-entrega 2."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from dotenv import load_dotenv
from pydantic import ValidationError

from chain import DEFAULT_MAX_RETRIES, PipelineOutputError, process_text

SAMPLE_ARCHITECTURE_TEXT = (
    "Nuestro servicio de pagos corre sobre una API desarrollada en FastAPI con caché "
    "distribuida en Redis y persistencia transaccional en PostgreSQL. Durante el último "
    "pico de tráfico se detectó un cuello de botella grave en el pool de conexiones "
    "concurrentes de la base de datos, provocando timeouts 504 intermitentes en producción."
)

SAMPLE_ERROR_LOG_TEXT = (
    "[ERROR] 2026-12-29T14:22:08Z pod/orders-worker-7c9f (Kubernetes/Docker): "
    "consumer lag crítico en el tópico 'orders.created' de Kafka (48.000 mensajes pendientes). "
    "Fallaron 3 reintentos al insertar en PostgreSQL: 'too many clients already'."
)

AMBIGUOUS_STRESS_TEST_TEXT = (
    "Ayer hubo una reunión larga donde se comentó que algunas cosas están un poco lentas "
    "y que quizás habría que revisar el sistema la próxima semana, aunque nadie confirmó "
    "qué herramienta falla ni cuán urgente es el tema."
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta el pipeline asíncrono de extracción de entidades técnicas "
            "(Pre-entrega 2)."
        )
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Texto técnico personalizado a procesar en lugar de los ejemplos integrados.",
    )
    parser.add_argument(
        "--only-example",
        action="store_true",
        help="Ejecuta únicamente el ejemplo principal de arquitectura (sin prueba de estrés).",
    )
    parser.add_argument(
        "--include-log-example",
        action="store_true",
        help="Incluye además el ejemplo de log de error en Kubernetes/Kafka/PostgreSQL.",
    )
    parser.add_argument(
        "--provider",
        choices=("openai", "anthropic"),
        default=None,
        help="Sobrescribe temporalmente el valor de LLM_PROVIDER definido en .env.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Cantidad máxima de reintentos automáticos (por defecto: {DEFAULT_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING"),
        default="INFO",
        help="Nivel de detalle de los logs de validación y reintentos.",
    )
    return parser.parse_args()


def _configure_logging(level_name: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level_name),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


async def _run_case(
    title: str,
    text: str,
    *,
    provider: str | None,
    max_retries: int,
    expect_possible_rejection: bool = False,
) -> bool:
    """Ejecuta un caso del pipeline e imprime la salida JSON validada o el rechazo controlado."""
    print(f"\n=== {title} ===")
    print(f"Entrada: {text}\n")
    try:
        result = await process_text(
            text,
            provider=provider,
            max_retries=max_retries,
        )
    except ValueError as exc:
        if isinstance(exc, (ValidationError, PipelineOutputError)):
            prefix = (
                "Prueba de estrés — el validador rechazó la salida tras los reintentos"
                if expect_possible_rejection
                else "Error de validación/salida del pipeline"
            )
            print(f"[{prefix}] {type(exc).__name__}: {exc}")
            return expect_possible_rejection
        print(f"[Error de configuración] {exc}")
        print(
            "Copia .env.example a .env y define LLM_PROVIDER ('openai' o 'anthropic') "
            "junto con la API key correspondiente."
        )
        return False

    if expect_possible_rejection:
        print("[Prueba de estrés] El modelo se recuperó y generó un objeto válido:")
    else:
        print("Salida validada (JSON):")
    print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return True


async def main() -> None:
    """Punto de entrada asíncrono del script de demostración."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = _parse_args()
    _configure_logging(args.log_level)
    load_dotenv()

    if args.text is not None:
        ok = await _run_case(
            "Texto personalizado",
            args.text,
            provider=args.provider,
            max_retries=args.max_retries,
        )
        if not ok:
            sys.exit(1)
        return

    ok = await _run_case(
        "Ejemplo principal (Arquitectura)",
        SAMPLE_ARCHITECTURE_TEXT,
        provider=args.provider,
        max_retries=args.max_retries,
    )
    if not ok:
        sys.exit(1)

    if args.include_log_example:
        ok = await _run_case(
            "Ejemplo adicional (Log de error)",
            SAMPLE_ERROR_LOG_TEXT,
            provider=args.provider,
            max_retries=args.max_retries,
        )
        if not ok:
            sys.exit(1)

    if not args.only_example:
        await _run_case(
            "Prueba de estrés (Texto ambiguo sin tecnologías explícitas)",
            AMBIGUOUS_STRESS_TEST_TEXT,
            provider=args.provider,
            max_retries=args.max_retries,
            expect_possible_rejection=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
