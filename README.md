# Cliente de LLM Asíncrono y Pipeline de Extracción Validado

Repositorio en **Python 3.12** que reúne de forma compatible y sin conflictos dos entregas progresivas:

1. **Módulo 1 — Cliente de LLM Robusto y Asíncrono**: capa unificada y no bloqueante para **OpenAI** y **Anthropic**, con validación Pydantic, generación completa, *streaming* token a token, intercambio de proveedor vía `.env` y reintentos con *backoff* exponencial.
2. **Pre-entrega 2 — Pipeline LCEL de Extracción de Entidades Técnicas**: cadena construida con **LangChain LCEL** (`ChatPromptTemplate | model.with_structured_output(...)`) que extrae entidades técnicas validadas con Pydantic (`tecnologias`, `nivel_de_criticidad`, `resumen_tecnico`), detecta respuestas truncadas (`finish_reason` / `stop_reason`), incorpora reintentos automáticos (`.with_retry()`), función asíncrona `process_text()` con logs de validación y un mini-script de prueba con caso de estrés.

---

## Estructura del proyecto

- `schemas.py`: Modelos Pydantic compartidos:
  - **Módulo 1**: `ChatMessage` y `ModelConfig` (roles, contenido no vacío, temperatura `0.0`–`2.0` con alias `temperatura`, y `max_tokens > 0`).
  - **Pre-entrega 2**: `CriticalityLevel` (`baja`, `media`, `alta`) y `TechnicalEntityExtraction` (`tecnologias` no vacía y deduplicada, `nivel_de_criticidad` normalizado, `resumen_tecnico` mínimo 10 caracteres).
- `clients.py` *(Módulo 1)*: Clase abstracta `BaseLLMClient` e implementaciones asíncronas `OpenAIClient` (`AsyncOpenAI`) y `AnthropicClient` (`AsyncAnthropic`) con `generate()`, `stream()` y reintentos no bloqueantes.
- `manager.py` *(compartido)*: Fábrica `AsyncLLMManager` que lee y valida `LLM_PROVIDER` desde `.env` mediante `resolve_provider()` (reutilizado por `chain.py`) e instancia `BaseLLMClient`.
- `main.py` *(Módulo 1)*: Script de validación que consulta *"¿Qué es la entropía?"* en modo normal (`generate`) y *streaming* (`stream`).
- `test_clients.py` *(Módulo 1)*: Suite de pruebas unitarias (`unittest.IsolatedAsyncioTestCase`) para esquemas de chat, selección de proveedor, SDKs, *streaming*, reintentos y ausencia de bloqueo.
- `chain.py` *(Pre-entrega 2)*: Pipeline LCEL completo con `create_chat_model()`, `build_prompt_template()` (`ChatPromptTemplate` modular), `build_extraction_chain()` (con `.with_structured_output(..., include_raw=True)`, validación de `finish_reason`/`stop_reason` y `.with_retry()`), y función asíncrona `process_text()` con logs detallados.
- `run_pipeline.py` *(Pre-entrega 2)*: Mini-script asíncrono CLI que ejecuta ejemplos (arquitectura, log de error opcional o texto personalizado) y una prueba de estrés con texto ambiguo.
- `test_chain.py` *(Pre-entrega 2)*: Suite de pruebas unitarias y de estrés asíncronas (`unittest`) para el contrato Pydantic, `ChatPromptTemplate`, fábrica de modelos, truncamiento (`length`/`max_tokens`), rechazos (`refusal`), JSON malformado, errores de autenticación no reintentables y cumplimiento asíncrono.
- `.env.example`: Plantilla con las variables de entorno compartidas por ambas entregas.
- `requirements.txt`: Dependencias de Módulo 1 y Pre-entrega 2.

---

## Requisitos e instalación

Se requiere **Python 3.12**.

### Windows (PowerShell)

```powershell
# 1. Crear el entorno virtual con Python 3.12
py -3.12 -m venv .venv

# 2. Activar el entorno virtual (opcional si usás la ruta directa a .\.venv\Scripts\python.exe)
.\.venv\Scripts\Activate.ps1

# 3. Instalar dependencias
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux / macOS (Bash/Zsh)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Variables de entorno

Copia `.env.example` a `.env` y completa tus credenciales (la misma configuración sirve para Módulo 1 y Pre-entrega 2):

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS (Bash/Zsh):**

```bash
cp .env.example .env
```

Variables soportadas en `.env`:

| Variable | Obligatoria | Descripción | Valor de ejemplo |
| :--- | :--- | :--- | :--- |
| `LLM_PROVIDER` | Sí | Proveedor activo (`openai` o `anthropic`). | `openai` |
| `OPENAI_API_KEY` | Si `LLM_PROVIDER=openai` | API key de OpenAI. | `sk-proj-...` |
| `ANTHROPIC_API_KEY` | Si `LLM_PROVIDER=anthropic` | API key de Anthropic. | `sk-ant-...` |
| `OPENAI_MODEL` | No | Modelo por defecto para OpenAI. | `gpt-6-luna` |
| `ANTHROPIC_MODEL` | No | Modelo por defecto para Anthropic. | `claude-haiku-5-5` |

Para cambiar de proveedor sin tocar el código, modifica `LLM_PROVIDER=anthropic` (u `openai`) en `.env`.

---

## Cómo ejecutar

### Módulo 1 — Cliente LLM Asíncrono (`main.py`)

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe main.py
```

**Linux / macOS (Bash/Zsh):**

```bash
.venv/bin/python main.py
```

### Pre-entrega 2 — Pipeline LCEL de Extracción (`run_pipeline.py`)

**Windows (PowerShell):**

```powershell
# Ejecuta el ejemplo principal de arquitectura + prueba de estrés con texto ambiguo
.\.venv\Scripts\python.exe run_pipeline.py

# Incluir también el ejemplo de log de error
.\.venv\Scripts\python.exe run_pipeline.py --include-log-example

# Ejecutar solo el ejemplo principal
.\.venv\Scripts\python.exe run_pipeline.py --only-example

# Probar un texto personalizado (y opcionalmente cambiar proveedor/reintentos/logs)
.\.venv\Scripts\python.exe run_pipeline.py --text "Error 500 en FastAPI al conectar con Redis." --provider openai --max-retries 2 --log-level DEBUG
```

**Linux / macOS (Bash/Zsh):**

```bash
# Ejecuta el ejemplo principal de arquitectura + prueba de estrés con texto ambiguo
.venv/bin/python run_pipeline.py

# Incluir también el ejemplo de log de error
.venv/bin/python run_pipeline.py --include-log-example

# Ejecutar solo el ejemplo principal
.venv/bin/python run_pipeline.py --only-example

# Probar un texto personalizado (y opcionalmente cambiar proveedor/reintentos/logs)
.venv/bin/python run_pipeline.py --text "Error 500 en FastAPI al conectar con Redis." --provider openai --max-retries 2 --log-level DEBUG
```

### Ejemplo de salida JSON esperada (Pre-entrega 2)

**Entrada de ejemplo:**

> Nuestro servicio de pagos corre sobre una API desarrollada en FastAPI con caché distribuida en Redis y persistencia transaccional en PostgreSQL. Durante el último pico de tráfico se detectó un cuello de botella grave en el pool de conexiones concurrentes de la base de datos, provocando timeouts 504 intermitentes en producción.

**Salida validada (`TechnicalEntityExtraction`):**

```json
{
  "tecnologias": ["FastAPI", "Redis", "PostgreSQL"],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "API con caché en Redis y persistencia en PostgreSQL; cuello de botella en conexiones concurrentes."
}
```

### Pruebas unitarias (ambas entregas)

**Windows (PowerShell):**

```powershell
# Todas las suites juntas
.\.venv\Scripts\python.exe -m unittest -v test_clients.py test_chain.py

# O por separado
.\.venv\Scripts\python.exe -m unittest -v test_clients.py
.\.venv\Scripts\python.exe -m unittest -v test_chain.py
```

**Linux / macOS (Bash/Zsh):**

```bash
# Todas las suites juntas
.venv/bin/python -m unittest -v test_clients.py test_chain.py

# O por separado
.venv/bin/python -m unittest -v test_clients.py
.venv/bin/python -m unittest -v test_chain.py
```

---

## Decisiones de diseño

### Módulo 1
- **Asincronía real sin bloqueo del Event Loop**: Se utilizan exclusivamente `AsyncOpenAI`, `AsyncAnthropic` y `await asyncio.sleep(...)` para *backoff* entre reintentos (nunca `time.sleep` ni clientes síncronos).
- **Interfaz homogénea entre proveedores**: `AnthropicClient` extrae automáticamente los mensajes con `role="system"` al parámetro superior `system` y omite `temperature` por compatibilidad con modelos recientes como `claude-haiku-5-5`, manteniendo `ModelConfig` común. Del mismo modo, `OpenAIClient` omite `temperature` automáticamente para modelos que solo aceptan el valor por defecto (`gpt-6-luna`, `gpt-5*`, `o1*`, `o3*`, `o4*`) y la sigue enviando para modelos que sí la admiten (como `gpt-4o-mini`).
- **Resiliencia ante errores y *streaming* seguro**: Errores de autenticación (`401`), permisos (`403`), límite de tasa (`429`), *timeout* y red devuelven mensajes controlados. En `stream()`, solo se reintenta antes de emitir el primer token para evitar duplicar texto.

### Pre-entrega 2
- **Reutilización de la lógica de Módulo 1**: `chain.py` reutiliza `AsyncLLMManager.resolve_provider()`, `openai_supports_custom_temperature()` y `ModelConfig` para seleccionar `ChatOpenAI` o `ChatAnthropic` desde `.env`, omitiendo `temperature` automáticamente en Anthropic y en modelos OpenAI que solo aceptan el valor por defecto (como `gpt-6-luna`), mientras la mantiene para modelos compatibles (como `gpt-4o-mini`).
- **Prompt modular con `ChatPromptTemplate`**: Sin *f-strings* hardcodeadas dentro de la cadena; usa `{format_instructions}` (con valor por defecto mediante `.partial(...)`) y `{text}`.
- **Detección temprana de `finish_reason` / `stop_reason`**: La cadena usa `.with_structured_output(TechnicalEntityExtraction, include_raw=True)` y revisa `finish_reason` (OpenAI), `stop_reason` (Anthropic), respuestas `incomplete` y `refusal` **antes** de transformar el objeto `parsed`. Si la salida se cortó por falta de tokens (`length`, `max_tokens`, etc.), lanza `IncompleteOutputError` para forzar el reintento.
- **Resiliencia selectiva con `.with_retry()`**: Reintenta automáticamente ante salidas truncadas, JSON malformado, errores de validación Pydantic o fallos transitorios de red/rate limit (`max_retries=2` por defecto = hasta 3 intentos), pero falla rápido sin reintentar ante errores de autenticación (`401`).
- **Observabilidad y prueba de estrés**: `process_text()` ejecuta `.ainvoke()` de forma asíncrona, registra con `logging` el intento actual, `finish_reason`, errores de validación/parseo y duración total. `run_pipeline.py` incluye un texto ambiguo sin tecnologías concretas para observar si el validador lanza `ValidationError` tras agotar reintentos o si el modelo se recupera.
- **Compatibilidad con `json_schema` estricto**: Las validaciones de no-vacío y longitud mínima de `TechnicalEntityExtraction` se aplican en `@field_validator` de Pydantic para evitar keywords JSON Schema no soportadas por modo estricto en algunos proveedores.
