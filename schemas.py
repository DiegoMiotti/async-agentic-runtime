"""Esquemas de validación Pydantic para cliente LLM (Módulo 1) y extracción de entidades (Pre-entrega 2)."""

from enum import StrEnum
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

RoleType = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """Mensaje estructurado de conversación para un modelo de lenguaje."""

    model_config = ConfigDict(extra="forbid")

    role: RoleType = Field(
        ...,
        description="Rol del mensaje: 'system', 'user' o 'assistant'.",
    )
    content: str = Field(
        ...,
        min_length=1,
        description="Contenido textual del mensaje.",
    )

    @field_validator("content")
    @classmethod
    def validate_non_blank_content(cls, value: str) -> str:
        """Rechaza mensajes cuyo contenido contenga únicamente espacios en blanco."""
        if not value.strip():
            raise ValueError(
                "El contenido del mensaje no puede estar vacío ni contener solo espacios."
            )
        return value


class ModelConfig(BaseModel):
    """Configuración de generación validada para los clientes de LLM."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        validation_alias=AliasChoices("temperature", "temperatura"),
        description="Temperatura de muestreo entre 0.0 y 2.0.",
    )
    max_tokens: int = Field(
        default=512,
        gt=0,
        description="Máximo de tokens de salida (mayor que 0).",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        description="Modelo opcional para sobrescribir el modelo por defecto del cliente.",
    )

    @property
    def temperatura(self) -> float:
        """Alias de lectura en español para `temperature`."""
        return self.temperature


class CriticalityLevel(StrEnum):
    """Nivel de criticidad técnica u operativa extraído del texto."""

    BAJA = "baja"
    MEDIA = "media"
    ALTA = "alta"


class TechnicalEntityExtraction(BaseModel):
    """Contrato Pydantic para la salida validada del pipeline de extracción técnica."""

    model_config = ConfigDict(extra="forbid")

    tecnologias: list[str] = Field(
        ...,
        description=(
            "Lista no vacía de tecnologías, lenguajes, frameworks, bases de datos "
            "o herramientas técnicas mencionadas en el texto."
        ),
    )
    nivel_de_criticidad: CriticalityLevel = Field(
        ...,
        description=(
            "Nivel de criticidad técnica u operativa detectado en el texto: "
            "'baja', 'media' o 'alta'."
        ),
    )
    resumen_tecnico: str = Field(
        ...,
        description=(
            "Resumen técnico conciso (1 a 3 oraciones) del evento, problema "
            "o arquitectura descrita."
        ),
    )

    @field_validator("tecnologias")
    @classmethod
    def validate_technologies(cls, value: list[str]) -> list[str]:
        """Exige al menos una tecnología válida y deduplica sin distinguir mayúsculas."""
        if not value:
            raise ValueError(
                "La lista 'tecnologias' no puede estar vacía; debe incluir al menos una tecnología."
            )

        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            normalized_item = item.strip()
            if not normalized_item:
                raise ValueError("Cada tecnología debe ser un texto no vacío.")
            dedup_key = normalized_item.casefold()
            if dedup_key not in seen:
                seen.add(dedup_key)
                cleaned.append(normalized_item)

        if not cleaned:
            raise ValueError(
                "La lista 'tecnologias' no puede estar vacía; debe incluir al menos una tecnología."
            )
        return cleaned

    @field_validator("nivel_de_criticidad", mode="before")
    @classmethod
    def normalize_criticality(cls, value: object) -> object:
        """Normaliza mayúsculas y espacios antes de validar el enum de criticidad."""
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("resumen_tecnico")
    @classmethod
    def validate_technical_summary(cls, value: str) -> str:
        """Rechaza resúmenes vacíos o demasiado cortos para ser técnicamente útiles."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(
                "El campo 'resumen_tecnico' no puede estar vacío ni contener solo espacios."
            )
        if len(cleaned) < 10:
            raise ValueError(
                "El campo 'resumen_tecnico' debe tener al menos 10 caracteres."
            )
        return cleaned
