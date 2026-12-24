# mini-rag

[![CI](https://github.com/cedaniel200/mini-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/cedaniel200/mini-rag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/uv-261230?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.en.md)

Un RAG pequeño y legible: responde preguntas sobre uno o varios documentos
(Markdown, texto plano o PDF) usando solo esos documentos.

## Qué hace

Recibe una pregunta, busca los fragmentos de los documentos más parecidos y pide
al modelo una respuesta construida con ellos. Si la respuesta no está en los
documentos, lo dice.

## Cómo funciona

1. **Extraer y trocear**: cada formato se extrae en bloques (secciones `##`,
   párrafos o páginas) y un chunker los convierte en fragmentos; por defecto
   parte los bloques que superan 1800 caracteres con 180 de solapamiento.
2. **Vectorizar**: cada fragmento se convierte en un vector y se guarda en disco.
3. **Responder**: la pregunta se vectoriza, se buscan los fragmentos más parecidos
   y el modelo responde con ellos como única fuente.

La ingesta se ejecuta cuando cambia algún documento, el modelo de embeddings o
la configuración del chunker. Las consultas cargan el índice guardado y no
vuelven a vectorizar.

## Requisitos

- Python 3.11 o superior
- [uv](https://docs.astral.sh/uv/)
- Una clave de API compatible con OpenAI (por defecto, de [NVIDIA Build](https://build.nvidia.com))

## Puesta en marcha

```bash
git clone https://github.com/cedaniel200/mini-rag.git
cd mini-rag
uv sync --all-extras
cp .env.example .env      # completa MINI_RAG_API_KEY
uv run mini-rag-ingest
```

`.env` no se versiona: contiene la clave. `.env.example` sí, y documenta las
variables disponibles.

## Proveedores

Los modelos se configuran por capacidad y por proveedor. Proveedores registrados:

- **`nvidia`**: compatible con OpenAI; chat y embeddings (perfil por defecto).
- **`gemini`**: compatible con OpenAI; chat y embeddings.
- **`anthropic`**: nativo; solo chat (no ofrece embeddings).

Modelos por defecto:

| Proveedor | Chat | Embeddings |
|---|---|---|
| `nvidia` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | `nvidia/nemotron-3.5-embed-8b` |
| `gemini` | `gemini-3.8-flash` | `gemini-embedding-2-preview` |
| `anthropic` | `claude-sonnet-5-5` | — (no ofrece) |

Se sobrescriben con `MINI_RAG_CHAT_MODEL` y `MINI_RAG_EMBEDDING_MODEL`.

Para empezar basta con `MINI_RAG_API_KEY`: el perfil por defecto es `nvidia`
(URL base y modelos salen de ahí). Si alguno usa otro proveedor o clave, se
sobrescribe:

- **Chat**: `MINI_RAG_CHAT_PROVIDER`, `MINI_RAG_CHAT_API_KEY`,
  `MINI_RAG_CHAT_MODEL` y `MINI_RAG_CHAT_BASE_URL`.
- **Embeddings**: `MINI_RAG_EMBEDDING_PROVIDER`,
  `MINI_RAG_EMBEDDING_API_KEY`, `MINI_RAG_EMBEDDING_MODEL`,
  `MINI_RAG_EMBEDDING_BASE_URL` y `MINI_RAG_EMBEDDING_METRIC`.

El perfil solo aporta los valores por defecto: estas variables los sobrescriben.

Ejemplo con Gemini (compatible OpenAI, chat y embeddings):

```bash
MINI_RAG_CHAT_PROVIDER=gemini
MINI_RAG_CHAT_API_KEY=...
MINI_RAG_CHAT_MODEL=gemini-3.8-flash
MINI_RAG_EMBEDDING_PROVIDER=gemini
MINI_RAG_EMBEDDING_API_KEY=...
MINI_RAG_EMBEDDING_MODEL=gemini-embedding-2-preview
```

Ejemplo con Anthropic en chat y NVIDIA en embeddings (Anthropic no ofrece
embeddings):

```bash
MINI_RAG_CHAT_PROVIDER=anthropic
MINI_RAG_CHAT_API_KEY=...
MINI_RAG_CHAT_MODEL=claude-sonnet-5-5
MINI_RAG_EMBEDDING_PROVIDER=nvidia
MINI_RAG_EMBEDDING_API_KEY=...
```

### Reintentos, timeout y lotes

Las peticiones a los proveedores reintentan con backoff exponencial y jitter
ante `408`, `429`, `500`, `502`, `503` y `504`, y ante errores de red; no
reintentan otros `4xx` (`400`, `401`, `403`, `404`, `422`…). Si la respuesta
trae `Retry-After` numérico, se respeta (hasta 60 s). En streaming solo se
reintenta la apertura antes del primer token, nunca a mitad del flujo. Los
documentos se envían a embeddings por lotes.

Variables (defaults entre paréntesis):

- `MINI_RAG_PROVIDER_TIMEOUT` (60.0): timeout por petición, en segundos.
- `MINI_RAG_PROVIDER_MAX_RETRIES` (2): reintentos; `0` los desactiva.
- `MINI_RAG_PROVIDER_BACKOFF` (0.5): base del backoff, en segundos; `0` no espera.
- `MINI_RAG_EMBEDDING_BATCH_SIZE` (64): textos por petición de embeddings.

### Agregar un proveedor

Cada proveedor vive en su módulo en `infrastructure/outbound/providers/`.
Agregar uno es crear su módulo y añadir su entrada en `registry.py`; quitarlo es
borrar ambos. Si necesita variables de entorno propias (región, deployment…),
las lee y valida en su propio módulo. Un proveedor puede ofrecer solo una
capacidad (chat o embeddings).

- **Compatible con OpenAI**: solo perfil(es) (`CHAT_PROFILE` y/o
  `EMBEDDING_PROFILE`) y `build_chat`/`build_embedder` reutilizando
  `openai_compatible.py` (como `nvidia.py` o `gemini.py`).
- **API propia (no compatible con OpenAI)**: perfil(es) + un **adaptador** que
  implemente `LanguageModel` y/o `Embedder` (como `anthropic.py`).

Si quitas el proveedor por defecto, cambia `DEFAULT_PROVIDER` en
`providers/config.py`.

## Vector store

El vector store por defecto es **numpy**: guarda `matrix.npy` y `chunks.json` en
`MINI_RAG_INDEX_DIR` (por defecto `index/`), sin servicios externos. El
manifiesto vive aparte en `MINI_RAG_MANIFEST_DIR` (por defecto `index/`).

Para usar **Qdrant**:

```bash
uv sync --extra qdrant      # ya está con `uv sync --all-extras`
```

```bash
MINI_RAG_VECTOR_STORE=qdrant
# Modo local (sin servidor):
MINI_RAG_QDRANT_PATH=qdrant-data
# O servidor:
# MINI_RAG_QDRANT_URL=http://localhost:6333
# MINI_RAG_QDRANT_API_KEY=
MINI_RAG_QDRANT_COLLECTION=mini_rag
# MINI_RAG_QDRANT_BATCH_SIZE=256
# MINI_RAG_QDRANT_MAX_RETRIES=3
# MINI_RAG_QDRANT_TIMEOUT=5
# MINI_RAG_QDRANT_HNSW_M=16
# MINI_RAG_QDRANT_HNSW_EF_CONSTRUCT=100
```

El nombre lógico de la colección es un **alias** que apunta a una colección
física versionada (`<colección>__<id>`). Cada `replace` crea la colección nueva
con el índice HNSW configurado (`MINI_RAG_QDRANT_HNSW_M`, por defecto `16`, y
`MINI_RAG_QDRANT_HNSW_EF_CONSTRUCT`, por defecto `100`), sube los puntos por
lotes de `MINI_RAG_QDRANT_BATCH_SIZE` (por defecto `256`) con hasta
`MINI_RAG_QDRANT_MAX_RETRIES` reintentos (por defecto `3`) ante errores
transitorios y espera la confirmación del servidor, cambia el alias de forma
atómica con `update_collection_aliases` y después elimina las colecciones
antiguas. La conexión usa `MINI_RAG_QDRANT_TIMEOUT` segundos (por defecto `5`)
tanto en modo servidor como local. Si el `replace` está vacío, borra el alias y
todas las colecciones asociadas y las búsquedas devuelven `[]`. Las búsquedas
llaman directamente a `query_points` sobre el alias, sin `collection_exists` ni
`get_collection`. Si existe una colección real con el nombre lógico
(instalaciones anteriores a los alias), se migra en el siguiente `replace`
eliminándola justo antes de crear el alias. En modo local, las operaciones del
índice se serializan con un lock de proceso único para poder compartir el
cliente entre hilos.

### Métrica de similitud

`MINI_RAG_EMBEDDING_METRIC` (por defecto `cosine`) elige la métrica con la que
se comparan los vectores; por ahora la única soportada es `cosine`. La misma
variable alimenta la identidad de embeddings del manifiesto y la configuración
de cualquier índice, y cambiarla invalida el manifiesto y obliga a reingestar.

El contrato de `score` en los fragmentos recuperados y en las citas es «mayor es
mejor». Con `cosine` es la similitud de coseno. La escala depende de la métrica
y las puntuaciones no son comparables entre métricas.

Para añadir otra métrica hay que ampliar `SimilarityMetric` en el dominio y
mapearla en cada adaptador de índice que se use: en Qdrant a `Distance`, en
PostgreSQL a su opclass HNSW, operador y expresión de score, y en NumPy al
cálculo de la búsqueda. La aplicación, el HTTP y la ingesta no cambian.

Para usar **PostgreSQL con `pgvector`**:

```bash
uv sync --extra postgres
```

```bash
MINI_RAG_VECTOR_STORE=postgres
MINI_RAG_POSTGRES_URL=postgresql://mini_rag:mini_rag@localhost:5432/mini_rag
# MINI_RAG_POSTGRES_TABLE=mini_rag_chunks
# MINI_RAG_POSTGRES_POOL_MIN_SIZE=1
# MINI_RAG_POSTGRES_POOL_MAX_SIZE=10
# MINI_RAG_POSTGRES_HNSW_M=16
# MINI_RAG_POSTGRES_HNSW_EF_CONSTRUCTION=64
# MINI_RAG_POSTGRES_LOCK_TIMEOUT_MS=5000
```

Necesita la extensión `vector` en la base de datos: el adaptador ejecuta
`CREATE EXTENSION IF NOT EXISTS vector`. `replace` serializa ingestas
concurrentes con un advisory lock de sesión de PostgreSQL y trabaja en fases
separadas: carga la tabla staging `<tabla>__new` con `COPY` en su propia
transacción, construye su índice HNSW en otra y hace un swap corto en una
tercera transacción que sustituye la tabla y renombra el índice. El swap fija
`lock_timeout` con `MINI_RAG_POSTGRES_LOCK_TIMEOUT_MS` (por defecto `5000`; `0`
lo desactiva); si falla una fase antes del swap o vence el timeout, se limpia la
tabla staging y la tabla vigente queda intacta. El índice HNSW usa `vector` con
`vector_cosine_ops` hasta 2000 dimensiones y `halfvec` de expresión con
`halfvec_cosine_ops` hasta 4000, usando la búsqueda la misma expresión; por
encima de 4000 dimensiones pgvector no permite índice ANN, se registra un
warning en `mini_rag.postgres` y se usa búsqueda exacta. Sus parámetros de
construcción son `MINI_RAG_POSTGRES_HNSW_M` (por defecto `16`, rango `2–100`) y
`MINI_RAG_POSTGRES_HNSW_EF_CONSTRUCTION` (por defecto `64`, rango `4–1000` y
`>= 2 * m`). Un `replace` vacío elimina la tabla y cualquier staging. Usa un
pool de conexiones (`psycopg_pool`) con `MINI_RAG_POSTGRES_POOL_MIN_SIZE` (por
defecto `1`) y `MINI_RAG_POSTGRES_POOL_MAX_SIZE` (por defecto `10`).

Los tres implementan el puerto `ChunkIndex` (`replace` y `search`) y viven cada
uno en su módulo (`numpy_index.py`, `qdrant_index.py`, `postgres_index.py`) con
su configuración y su adaptador; `registry.py` los carga de forma diferida. El
manifiesto (`MINI_RAG_MANIFEST_DIR/manifest.json`) guarda el vector store en
`ingestion_pipeline`: cambiar de vector store obliga a reingestar.

Para añadir otro (por ejemplo Milvus): crea un módulo en
`infrastructure/outbound/index/` que exponga `config_from_env()` y `create_index(config)`
con su configuración y adaptador, añade su entrada en
`infrastructure/outbound/index/registry.py` y súmalo a las pruebas de contrato
(`tests/infrastructure/test_chunk_index_contract.py`). Para quitar un store basta
borrar su módulo y su entrada del registro. El dominio y los casos de uso no
cambian.

## Ingesta

El índice se construye con el proceso `mini-rag-ingest` (o
`python -m mini_rag.infrastructure.inbound.ingestion`):

```bash
uv run mini-rag-ingest
```

La CLI y el endpoint HTTP solo consultan el índice guardado: no ingieren. Hay
que repetir la ingesta cuando cambian los documentos, el modelo o la
configuración de embeddings, o el chunker. La CLI detecta el índice obsoleto y
pide reingestar; el endpoint HTTP comprueba la frescura en cada petición y
responde `409` si el índice no corresponde, indicando ejecutar
`mini-rag-ingest`.

### Cambiar los documentos

1. Reemplaza o agrega archivos. `MINI_RAG_DOCUMENT` admite una ruta, varias
   separadas por coma o una carpeta con archivos `.md`, `.txt` y `.pdf` de
   primer nivel (solo los archivos directamente dentro de la carpeta; no
   subcarpetas), en orden de nombre. Ejemplo:
   `MINI_RAG_DOCUMENT=doc1.md,doc2.txt,doc3.pdf,doc4.md`. Los documentos no
   pueden compartir nombre.
2. Si cambias las rutas, ajusta `MINI_RAG_DOCUMENT` en `.env`.
3. Ejecuta `uv run mini-rag-ingest`.

La CLI `mini-rag ask` falla hasta que ejecutes la ingesta: el índice guardado
corresponde a otros documentos o a otro modelo de embeddings.

### Caché de embeddings

La ingesta guarda los vectores de los fragmentos en una caché SQLite persistente
en `<MINI_RAG_MANIFEST_DIR>/embedding-cache.sqlite3` (por defecto
`index/embedding-cache.sqlite3`). Se configura con
`MINI_RAG_EMBEDDING_CACHE` (ruta del archivo, o `off` para desactivarla). La
clave de cada vector combina la identidad de embeddings (proveedor, modelo,
modalidades, esquema de entrada y métrica) con el contenido de la entrada sin
incluir su localización: si cambias el modelo o la métrica, las claves cambian y
la caché se invalida sola. La caché se consulta y se escribe por lotes: los
fragmentos sin cambios se reutilizan y solo se vectorizan los nuevos o
cambiados. No evita el
`replace` del índice: la reindexación se ejecuta igual, pero sin volver a pedir
al proveedor los vectores ya conocidos. Si la caché falla, la ingesta continúa
con el embedder real y registra un warning en `mini_rag.cache`; las consultas no
se cachean. Para limpiarla basta borrar el archivo.

## Uso

El índice ya ingerido se consulta de dos formas: la **CLI** y el **endpoint HTTP**.

### CLI

```bash
uv run mini-rag ask "¿Cuánta agua tiene la miel?"
```

```text
Hola. Según el documento, la miel tiene alrededor del 18 % de agua. ¡Hasta luego!

Secciones consultadas: Composición
```

![Ejemplo de uso en la terminal](docs/demo.svg)

Si no hay índice o el documento cambió desde la última ingesta, `ask` lo detecta
y pide ejecutar `ingest` antes de responder.

Para ver la respuesta en fragmentos según se generan:

```bash
uv run mini-rag ask --stream "¿Cuánta agua tiene la miel?"
```

En modo `--stream` el texto se imprime según llega y se le quita el formato
Markdown de forma incremental (mismas reglas que el modo normal); las secciones
consultadas se muestran al final.

Por defecto el CLI quita el formato Markdown para que se lea en cualquier
terminal. Si tu visor lo renderiza (o quieres el Markdown crudo):

```bash
uv run mini-rag ask --markdown "¿Cuánta agua tiene la miel?"
```

`--markdown` también aplica con `--stream` (los fragmentos salen tal cual).

### HTTP

El endpoint HTTP es opcional y está separado de la CLI:

```bash
uv sync --extra http       # ya está con `uv sync --all-extras`
uv run mini-rag-http       # o: uv run python -m mini_rag.infrastructure.inbound.http
```

Variables: `MINI_RAG_HTTP_HOST` (por defecto `127.0.0.1`),
`MINI_RAG_HTTP_PORT` (por defecto `8000`), `MINI_RAG_HTTP_AUTH` (por defecto
`required`) y `MINI_RAG_HTTP_API_KEY` (una o varias claves separadas por coma).
Salvo `/chat` (SSE), las respuestas son JSON UTF-8. Sirve el índice ya ingerido
(la ingesta es el proceso aparte `mini-rag-ingest`, no un endpoint).

La autenticación Bearer es obligatoria por defecto en `/ask` y `/chat`: sin
cabecera `Authorization: Bearer <clave>` o con una clave incorrecta responden
`401` con `WWW-Authenticate: Bearer`. `MINI_RAG_HTTP_API_KEY` admite varias
claves separadas por coma para rotarlas sin reiniciar el servicio. Para
desarrollo local puedes desactivarla con `MINI_RAG_HTTP_AUTH=off`. Los probes
`/health` y `/ready` son públicos.

Las claves se validan mediante el puerto `ApiKeyVerifier` (`domain/ports.py`);
el adaptador por defecto `EnvApiKeys` vive en
`infrastructure/outbound/auth/` y lee `MINI_RAG_HTTP_API_KEY`. Para usar otra
fuente (Postgres, Vault, etc.), implementa el puerto en un adaptador outbound y
cambia `build_api_key_verifier()` en `wiring.py`, sin tocar el HTTP.

Cada respuesta incluye `X-Request-ID` (se respeta el entrante si es válido o se
genera uno) y cada petición registra una línea JSON con `event`, `request_id`,
`method`, `path`, `status` y `duration_ms`, sin cuerpo, query, cabeceras ni
claves. El nivel se controla con `MINI_RAG_LOG_LEVEL` (por defecto `INFO`).

El servicio se construye una sola vez al arrancar (índice, embedder, modelo y
pool de PostgreSQL) y se cierra al apagar. Comprueba la frescura del índice en
cada petición y responde `409` si no corresponde a los documentos, modelo o
pipeline actuales, indicando ejecutar `mini-rag-ingest`; reingestar no requiere
reiniciar el servidor. Una configuración inválida impide arrancar.

Si el proveedor falla al responder una pregunta, `/ask` y la preparación de
`/chat` responden `502` con `{"detail": "fallo del proveedor"}`; si se agota el
tiempo de espera, `504` con
`{"detail": "tiempo de espera agotado del proveedor"}`. El detalle es genérico y
no incluye el error interno del proveedor. Si el fallo ocurre con el stream ya
abierto en `/chat`, se mantiene `event: error`.

#### `POST /ask`

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer $MINI_RAG_HTTP_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"question": "¿Cuánta agua tiene la miel?"}'
```

Respuesta (`200`, `application/json`):

```json
{
  "answer": "Hola. Según el documento, la miel contiene un 18 % de agua. Hasta luego.",
  "citations": [
    {
      "id": "46191f363bed71b9",
      "source": "documento.md",
      "section": "Composición",
      "text": "La miel contiene un 18 % de agua.",
      "page": null,
      "media": [],
      "score": 0.632906
    }
  ]
}
```

- `page` es `null` salvo en PDF (número de página); `media` es una lista de
  `{"kind", "mime_type", "digest", "name"}`.
- `score` sigue el contrato «mayor es mejor» y, con la métrica por defecto
  `cosine`, es la similitud de coseno redondeada a 6 decimales.
- Pregunta vacía (`""`): `422` (validación); solo espacios: `400` con
  `{"detail": "la pregunta no puede estar vacía"}`.
- Sin autorización o con clave incorrecta: `401` con `WWW-Authenticate: Bearer`
  y `{"detail": "no autorizado"}`.
- Índice obsoleto: `409` con
  `{"detail": "<motivo>. Ejecuta `mini-rag-ingest`."}`.

#### `POST /chat`

Mismo cuerpo que `/ask`; responde SSE (`text/event-stream`):

```bash
curl -N -s -X POST http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer $MINI_RAG_HTTP_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"question": "¿Cuánta agua tiene la miel?"}'
```

```text
event: citations
data: [{"id": "46191f363bed71b9", "source": "documento.md", "section": "Composición", "text": "La miel contiene un 18 % de agua.", "page": null, "media": [], "score": 0.632906}]

event: token
data: {"text": "Hola. "}

event: token
data: {"text": "Según el documento, la miel contiene un 18 % de agua. "}

event: token
data: {"text": "Hasta luego."}

event: done
data: {}
```

- `citations` llega antes de los tokens; cada `event: token` es un fragmento
  (`{"text": "..."}`).
- Si el modelo falla con el stream ya abierto: `event: error` con
  `{"detail": "..."}` y sin `event: done`.
- Pregunta vacía o solo espacios: mismo `422`/`400` que `/ask`.
- Sin autorización o con clave incorrecta: mismo `401` que `/ask`.
- Índice obsoleto: mismo `409` JSON que `/ask` antes de abrir el stream SSE (no
  un evento SSE).

#### `GET /health`

Liveness: responde `200` mientras el proceso esté vivo, aunque el índice no
esté listo. Es público y no requiere autorización.

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{"status":"ok"}
```

#### `GET /ready`

Readiness: es público y no requiere autorización. Comprueba que el índice
responde (`ping` a la dependencia) y que está fresco respecto a los documentos,
modelo y pipeline actuales.

```bash
curl -s http://127.0.0.1:8000/ready
```

```json
{"status":"ready"}
```

- Listo: `200` con `{"status": "ready"}`.
- Índice obsoleto: `503` con
  `{"status": "not_ready", "detail": "<motivo>"}`.
- Dependencia no disponible: `503` con
  `{"status": "not_ready", "detail": "dependencia no disponible"}` (sin exponer
  el error interno).

## QA (interno)

La capa QA (`mini_rag.qa`) tiene dos comandos internos para el pipeline de
evaluación —el eval que corre en CI— y para inspeccionar el índice. **No forman
parte del paquete publicado**: viven en el código fuente, se ejecutan con
`python -m`, y no son la interfaz para un usuario.

```bash
uv run python -m mini_rag.qa.trace "¿Cuánta agua tiene la miel?"
uv run python -m mini_rag.qa.retrieve "¿Cuánta agua tiene la miel?"
```

`trace` devuelve la respuesta, el modelo y las citas; `retrieve`, solo los
fragmentos, sin llamar al modelo de chat.

Salida de `trace`:

```json
{
  "schema": 2,
  "question": "¿Cuánta agua tiene la miel?",
  "answer": "Hola. Según el documento…",
  "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
  "citations": [
    {
      "id": "46191f363bed71b9",
      "source": "documento.md",
      "section": "Composición",
      "page": null,
      "text": "…",
      "media": [],
      "score": 0.632906
    }
  ]
}
```

- `schema` versiona el contrato: un cambio de forma no rompe el eval en silencio.
- `score` es la similitud de coseno (mayor es mejor; no comparable entre
  métricas), no un porcentaje.
- Los errores van a `stderr` y el código de salida es `1`.
- La traza se guarda redirigiendo a `traces/`, que no se versiona.

`retrieve` devuelve el mismo objeto sin `answer` ni `model`.

El **wheel** publicado (el paquete instalable `.whl` que se publica para instalar
el producto) excluye `mini_rag.qa`: quien instala el producto no tiene estos
comandos.

## Estructura

```text
src/mini_rag/
├── domain/                    # modelos y puertos, sin dependencias
├── application/               # casos de uso: ingesta, recuperación y consulta
├── infrastructure/
│   ├── inbound/               # adaptadores de entrada
│   │   ├── cli/               # `mini-rag` (ask)
│   │   ├── http/              # `mini-rag-http` (FastAPI)
│   │   └── ingestion/         # `mini-rag-ingest`
│   ├── outbound/              # adaptadores de salida
│   │   ├── document/          # extractores, parsers, chunkers
│   │   ├── cache/             # caché persistente de embeddings
│   │   ├── index/             # NumPy, Qdrant, PostgreSQL y manifiesto
│   │   └── providers/         # perfiles y clientes de modelos
│   ├── presentation/          # utilidad compartida de presentación (Markdown)
│   ├── settings.py            # configuración de la aplicación
│   └── wiring.py              # raíz de composición
└── qa/                        # comandos internos: traza y recuperación
docs/                          # ejemplo visual de la CLI
scripts/                       # prepara la rama de práctica
documento.md                   # documento de ejemplo
index/                         # generado por `ingest`; no se versiona
traces/                        # trazas de la superficie interna; no se versiona
```

### Arquitectura

Las dependencias apuntan hacia dentro:

- **`domain/`**: modelos y puertos; solo depende de la biblioteca estándar.
- **`application/`**: casos de uso; depende solo de `domain`.
- **`infrastructure/outbound/`**: implementa los puertos (documentos, índices, proveedores); depende de `domain`.
- **`infrastructure/inbound/`**: entrada (`cli`, `http`, `ingestion`); llama a `application` y a `wiring`, y no importa `outbound` directamente.
- **`infrastructure/presentation/`**: utilidades puras compartidas; sin dependencias externas.
- **`infrastructure/wiring.py`**: única raíz de composición que conecta entrada y salida.
- **`qa/`**: superficie interna de inspección, fuera del wheel.

Los contratos de capas viven en `[tool.importlinter]` (`pyproject.toml`) y
`tests/architecture/test_layers.py` los ejecuta dentro de `pytest` (también se
puede correr `uv run lint-imports`). `inbound` y `outbound` no se importan
directamente; `wiring.py` es el único puente.

### Quitar adaptadores

La ingesta (`infrastructure/inbound/ingestion/`, script `mini-rag-ingest`), la
CLI de consultas (`infrastructure/inbound/cli/`, script `mini-rag`) y el HTTP
(`infrastructure/inbound/http/`, script `mini-rag-http`) son
adaptadores de entrada separados: todos llaman a los mismos casos de uso y
`wiring.py`. Para quitar uno:

- **Quitar HTTP**: borra `src/mini_rag/infrastructure/inbound/http/`, el extra `http`, el script
  `mini-rag-http` y `tests/http/`.
- **Quitar CLI**: borra `src/mini_rag/infrastructure/inbound/cli/`, el script `mini-rag` y sus tests; el
  endpoint sigue funcionando y `mini-rag-ingest` sigue indexando.
- **Quitar ingesta**: borra `src/mini_rag/infrastructure/inbound/ingestion/`, el script `mini-rag-ingest`
  y sus tests.

Al quitar cualquiera de ellos (o un adaptador de salida: proveedor o vector
store), retira también su entrada de `[tool.importlinter]` en `pyproject.toml`
y ejecuta `uv run pytest` (o `uv run lint-imports`).

`mini_rag.qa` es una superficie interna común (no depende de CLI ni HTTP); se
puede conservar o borrar aparte según el fork.

## Decisiones

- **Vector store intercambiable**: `ChunkIndex` (`replace`/`search`) tiene tres
  implementaciones: `NumpyIndex` (por defecto, sin servicios), `QdrantIndex` y
  `PostgresIndex` con `pgvector` (opcionales). Cada una vive con su
  configuración y adaptador en su módulo y se registra en `outbound/index/registry.py`
  con import diferido. `MINI_RAG_VECTOR_STORE` elige y el vector store queda en
  `ingestion_pipeline`; cambiarlo obliga a reingestar. Añadir otro (p. ej.
  Milvus) es un módulo nuevo + una entrada en el registro; quitarlo es borrar
  módulo y entrada. Las pruebas de contrato se ejecutan contra todos.
- **CLI, HTTP e ingesta separados**: son adaptadores de entrada sobre los mismos
  casos de uso; la ingesta es un proceso batch aparte (`mini-rag-ingest`) y
  `mini_rag.qa` es interno y común. Cada uno se puede quitar sin tocar el núcleo.
- **Utilidades de presentación compartidas**: `infrastructure/presentation/markdown.py` concentra
  la limpieza de Markdown (texto completo y flujo incremental), reutilizable por
  cualquier adaptador de entrada.
- **Proveedor por perfil, por capacidad y enchufable**: chat y embeddings se
  configuran por separado (proveedor, clave, URL y modelo). Cada proveedor vive
  con sus perfiles y adaptador en su módulo (`infrastructure/outbound/providers/nvidia.py`)
  y se registra en `registry.py` con import diferido; sumar uno es un módulo y
  una entrada, quitarlo es borrar ambos. Los compatibles con OpenAI reutilizan
  `openai_compatible.py`; uno con API propia implementa su adaptador.
- **Puertos y adaptadores**: el caso de uso no conoce al proveedor ni al
  modelo. Cambiar de modelo o de proveedor es cambiar configuración y perfil.
- **Ingesta separada de la consulta**: `ingest` vectoriza y guarda; `ask` carga
  el índice. Evita vectorizar el documento en cada pregunta.
- **El índice es un artefacto**: `index/` no se versiona. La ingesta guarda el
  hash del documento y es idempotente: si el documento, el modelo de embeddings
  y el pipeline de ingesta no cambiaron, no vuelve a llamar al modelo.
- **El índice está atado al documento, al modelo y al pipeline de ingesta**: el
  manifiesto (`index/manifest.json`) lleva `schema_version` y guarda
  `documents` (origen y hash de cada documento), `embedding` (proveedor, modelo,
  dimensión, modalidades, esquema de entrada y métrica) y
  `ingestion_pipeline` (pasos de ingesta; hoy la huella del chunker). Si cambia
  el documento, la configuración de embeddings, el pipeline de ingesta o el
  esquema, `ingest` reindexa y `ask` lo detecta antes de responder.
- **Embeddings por rol y con capacidad**: `Embedder` separa `embed_documents` y
  `embed_query`, y recibe `EmbeddingInput` (partes de texto o media). El perfil
  declara `modalities` y el manifiesto guarda `input_schema` (`parts-v1`). El
  adaptador compatible con OpenAI actual rechaza media con un error claro; un
  adaptador multimodal futuro implementa el mismo puerto.
- **Contenido por partes**: cada fragmento guarda `parts` (texto o `MediaRef`);
  el `id` deriva de origen, sección, página y partes. La cita incluye origen,
  página y referencias de media; los bytes de media no viven en el dominio.
- **Extracción y troceado separados**: cada formato (Markdown, texto plano y
  PDF; PDF con `pypdf`, Python puro) es un `DocumentExtractor` que devuelve
  bloques normalizados (sección, página, partes); un `Chunker` los convierte en
  fragmentos. Estrategias: `blocks` (uno por bloque) y `size` (límite de
  caracteres con solapamiento, por defecto 1800/180), con
  `MINI_RAG_CHUNKER`, `MINI_RAG_CHUNK_MAX_CHARS` y `MINI_RAG_CHUNK_OVERLAP`.
  El límite es en caracteres, no en tokens; los PDF escaneados sin texto no se
  leen.
- **Modelo de chat sin razonamiento**: Nemotron 3.5 Super puede razonar antes
  de responder; el perfil de NVIDIA lo apaga con
  `chat_template_kwargs.enable_thinking=false` para que la respuesta sea
  directa y respete el saludo, el contenido y la despedida.
- **Id derivado del contenido**: cada fragmento identifica origen, sección,
  página y partes. Reingestar no duplica, y es la clave del *upsert* futuro en
  una base.
- **Embeddings de 32 768 tokens**: el modelo de embeddings trunca las entradas
  largas; el chunker por defecto limita a 1800 caracteres, configurable.
- **Una pregunta por ejecución**: no hay conversación ni memoria entre preguntas.
- **Superficie interna separada**: la traza y la recuperación viven en
  `mini_rag.qa`, con `python -m`, y el wheel excluye ese paquete. Lo que necesita
  el pipeline de evaluación —los fragmentos y sus puntuaciones— no está en la
  interfaz del usuario, sino en la de QA.

## Pruebas

```bash
uv run pytest          # incluye los contratos de arquitectura (Import Linter)
uv run ruff check .
uv run lint-imports    # reporte directo de los contratos de arquitectura
```

Las pruebas cubren el dominio, la recuperación, la ingesta, el caso de uso y el
cliente con una sesión HTTP simulada. **La evaluación de la calidad de las
respuestas del modelo queda pendiente**: hoy se prueba que la app funciona, no
que responda bien.

Para las pruebas de integración de PostgreSQL, exporta
`MINI_RAG_TEST_POSTGRES_URL`, y para las de Qdrant contra un servidor real,
`MINI_RAG_TEST_QDRANT_URL` (en CI se definen con los servicios `pgvector` y
`Qdrant`; los tests de Qdrant se omiten si la variable no está definida).

## Práctica

Si quieres escribir las pruebas de evaluación (evals) desde cero, con un clon o un fork:

```bash
uv run python scripts/prepare_practice.py --push
```

Crea la rama `practice` desde el estado actual y quita `evals/`; el workflow de
evaluación queda como `eval.yml.example`. Hoy la rama es una copia de `main`;
cuando `main` tenga evaluaciones, nace sin ellas.

Si descargaste el ZIP, ejecuta el script sin `--push`: no hay repositorio git,
así que se limita a borrar `evals/` y renombrar el workflow, sin crear rama.

## CI

- `ci.yml`: lint, formato y pruebas en cada push y PR. No usa secretos.
- `ingest.yml`: reindexa cuando cambia el documento o el código. Usa el secreto
  `MINI_RAG_API_KEY` (Settings → Secrets and variables → Actions) y deja el
  índice como artefacto.

## Despliegue

Requiere Docker con BuildKit y Docker Compose v2. Copia `.env.example` a `.env`
y configura al menos `MINI_RAG_API_KEY` y `MINI_RAG_HTTP_API_KEY`: la
autenticación Bearer está activa por defecto (`MINI_RAG_HTTP_AUTH=required`);
`MINI_RAG_HTTP_AUTH=off` es solo para desarrollo local. Elige también
proveedor de chat/embeddings y vector store según las secciones anteriores.
`.env` no se versiona ni se incluye en la imagen. El `Dockerfile` cachea las
dependencias de `uv` con un cache mount de BuildKit y las separa del código
(`src/`), de modo que cambiar el código no reinstala dependencias. En
producción conviene fijar las imágenes base por digest o versión concreta en
lugar de usar etiquetas mutables como `qdrant/qdrant:latest`.

Imagen (el target por defecto es producción, `runtime`, sin `mini_rag.qa` ni
tests):

```bash
docker build -t mini-rag:local .
```

El `Dockerfile` define además dos targets que no se despliegan:

- `dev`: fuentes, tests, scripts y herramientas de desarrollo (`pytest`,
  `ruff`, `import-linter` y `git`); sirve para desarrollo y certificación con
  tests.
- `qa`: mismas dependencias de producción que `runtime` más la capa interna
  `mini_rag.qa` accesible desde `src/` (`PYTHONPATH=/app/src`); es un job
  puntual, sin puertos, y no sirve como API.

```bash
docker build --target dev -t mini-rag:dev .
docker build --target qa -t mini-rag:qa .
```

`mini_rag.qa` sigue fuera del wheel publicado (job `paquete`) y la imagen de
producción no lo incluye. `qa` no ingiere: ejecuta la ingesta antes con
`mini-rag-ingest` o `ingest` y después la QA contra el índice:

```bash
docker compose --profile qa run --rm qa python -m mini_rag.qa.trace "¿Cuánta agua tiene la miel?"
```

También se puede ejecutar sin Compose, con los mismos volúmenes:

```bash
docker run --rm --env-file .env \
  -e MINI_RAG_INDEX_DIR=/data/index \
  -e MINI_RAG_MANIFEST_DIR=/data/index \
  -e MINI_RAG_DOCUMENT=/data/documentos/documento.md \
  -v mini_rag_index:/data/index \
  -v "$PWD/documento.md:/data/documentos/documento.md:ro" \
  mini-rag:qa python -m mini_rag.qa.retrieve "¿Cuánta agua tiene la miel?"
```

Con el target `dev`, la certificación con tests se ejecuta con
`docker run --rm mini-rag:dev python -m pytest`.

Para ejecutar la API con el store NumPy por defecto:

```bash
docker run -d --name mini-rag --env-file .env \
  -p 127.0.0.1:8000:8000 \
  -e MINI_RAG_HTTP_HOST=0.0.0.0 \
  -e MINI_RAG_INDEX_DIR=/data/index \
  -e MINI_RAG_MANIFEST_DIR=/data/index \
  -e MINI_RAG_DOCUMENT=/data/documentos/documento.md \
  -v mini_rag_index:/data/index \
  -v "$PWD/documento.md:/data/documentos/documento.md:ro" \
  mini-rag:local
```

Y para ingestar (job puntual con los mismos volúmenes y variables):

```bash
docker run --rm --env-file .env \
  -e MINI_RAG_INDEX_DIR=/data/index \
  -e MINI_RAG_MANIFEST_DIR=/data/index \
  -e MINI_RAG_DOCUMENT=/data/documentos/documento.md \
  -v mini_rag_index:/data/index \
  -v "$PWD/documento.md:/data/documentos/documento.md:ro" \
  mini-rag:local mini-rag-ingest
```

Compose (equivale a lo anterior y añade los stores opcionales):

```bash
cp .env.example .env   # una sola vez; edita claves y proveedor
docker compose up -d --build api
docker compose --profile ingest run --rm ingest
```

- **Qdrant:** en `.env` configura
  `MINI_RAG_VECTOR_STORE=qdrant` y
  `MINI_RAG_QDRANT_URL=http://qdrant:6333` (opcionalmente
  `MINI_RAG_QDRANT_COLLECTION`). Arranca API y Qdrant con
  `docker compose --profile qdrant up -d --build` e ingesta con
  `docker compose --profile qdrant --profile ingest run --rm ingest`.
- **PostgreSQL:** en `.env` configura `MINI_RAG_VECTOR_STORE=postgres` y
  `MINI_RAG_POSTGRES_URL=postgresql://mini_rag:mini_rag@postgres:5432/mini_rag`
  (las credenciales por defecto de `compose.yaml` son `mini_rag`/`mini_rag` y
  base `mini_rag`; si las cambias con `MINI_RAG_POSTGRES_USER`,
  `MINI_RAG_POSTGRES_PASSWORD` y `MINI_RAG_POSTGRES_DB`, ajusta la URL).
  Arranca con `docker compose --profile postgres up -d --build` e ingesta con
  `docker compose --profile postgres --profile ingest run --rm ingest`.

`ingest` es un job puntual (`profiles: [ingest]`, sin `restart`): queda fuera
por defecto y no permanece levantado. Reejecútalo cada vez que cambien los
documentos, el modelo de embeddings, el chunker o el vector store; la API no
ingiere. Tras reingestar no hace falta reiniciarla: comprueba la frescura en
cada petición y responde `409` si el índice está obsoleto.

Operación:

- Los logs van a stdout en JSON de una línea (`docker compose logs -f api`).
- `/health` es liveness (público, `200` mientras el proceso viva); `/ready` es
  readiness (público, `503` si el índice está obsoleto o la dependencia no
  responde). El `HEALTHCHECK` de la imagen y de `api` usa `/health`.
- Al detenerse (`docker compose stop`/`down`), el lifespan cierra el pool de
  PostgreSQL, el cliente de Qdrant y el índice.
- `/ask` y `/chat` exigen `Authorization: Bearer` por defecto. El puerto de
  `api` solo se publica en `127.0.0.1`; para exposición pública ponlo detrás de
  un proxy inverso con TLS y rate limiting.
- La imagen no incluye secretos ni `.env`; `.dockerignore` los excluye del
  contexto de build.

Límites de escala:

- Varios procesos o réplicas sobre Qdrant: usa el servidor con
  `MINI_RAG_QDRANT_URL`; no uses `MINI_RAG_QDRANT_PATH` con más de un proceso
  porque el lock local es por proceso.
- NumPy admite un solo escritor: no ejecutes ingestas concurrentes sobre el
  mismo índice.
- Con PostgreSQL cada worker abre su propio pool: ajusta
  `MINI_RAG_POSTGRES_POOL_MAX_SIZE` (y `max_connections` del servidor) al número
  de workers.

## Limitaciones

- Una carpeta en `MINI_RAG_DOCUMENT` no se recorre en profundidad: solo sus
  archivos directos.
- Sin secciones `##`, un Markdown entero es un solo bloque (que el chunker
  puede partir por tamaño).
- El troceado por tamaño cuenta caracteres, no tokens: ajusta
  `MINI_RAG_CHUNK_MAX_CHARS` si tu modelo tiene un límite estricto.
- Los PDF escaneados (solo imagen) no tienen texto extraíble: necesitan OCR
  antes de indexarlos.
- Sin conversación: cada pregunta es independiente.
- Los identificadores de modelo caducan: un 410 con «end of life» significa
  elegir otro en el catálogo de la cuenta.
- El prompt está en español y asume documentos en español.
- El endpoint HTTP exige autenticación Bearer por defecto: para TLS y rate
  limiting, ponlo detrás de un proxy inverso.

## Nota para producción

El proyecto se ofrece «tal cual» (ver licencia MIT), sin garantía de idoneidad
para un entorno productivo. Si decides usarlo en producción, debes revisar y
ajustar por tu cuenta los controles de seguridad (autenticación, TLS, rate
limiting, gestión de secretos), observabilidad (logs, métricas, alertas,
respaldos) y despliegue que exija tu entorno. No se asume responsabilidad por
daños o incidencias derivados de su uso en producción.

## Licencia

MIT.
