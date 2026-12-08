# mini-rag

Un RAG pequeño y legible: responde preguntas sobre un documento Markdown usando
solo ese documento.

## Qué hace

Recibe una pregunta, busca los fragmentos del documento más parecidos y pide al
modelo una respuesta construida con ellos. Si la respuesta no está en el
documento, lo dice.

## Cómo funciona

1. **Trocear**: el documento se parte por secciones (`##`).
2. **Vectorizar**: cada sección se convierte en un vector y se guarda en memoria.
3. **Responder**: la pregunta se vectoriza, se buscan las secciones más parecidas
   y el modelo responde con ellas como única fuente.

## Requisitos

- Python 3.11 o superior
- [uv](https://docs.astral.sh/uv/)
- Una clave de API de [NVIDIA Build](https://build.nvidia.com)

## Puesta en marcha

```bash
git clone https://github.com/cedaniel200/mini-rag.git
cd mini-rag
uv sync --all-extras
cp .env.example .env      # completa NVIDIA_API_KEY
```

`.env` no se versiona: contiene la clave. `.env.example` sí, y documenta las
variables disponibles.

## Uso

```bash
uv run python app.py "¿Cuánta agua tiene la miel?"
```

```text
Hola. Según el documento, la miel tiene alrededor del 18 % de agua. Gracias.

Fuentes: Composición
```

## Estructura

```text
src/mini_rag/
├── domain/           # modelos y puertos, sin dependencias
├── application/      # caso de uso y prompt
└── infrastructure/   # NVIDIA, numpy, lectura de archivos
app.py                # entrada para `python app.py`
documento.md          # documento de ejemplo
```

## Decisiones

- **numpy en memoria** en lugar de una base vectorial. El documento es pequeño y
  así el ranking se entiende leyendo el código. Una base vectorial ligera es la
  mejora pendiente.
- **Puertos y adaptadores**: el caso de uso no conoce NVIDIA. Cambiar de
  proveedor es cambiar un archivo de `infrastructure`.
- **Nemotron 3 Super sin razonamiento**: el modelo por defecto puede razonar
  antes de responder; se apaga con `MINI_RAG_ENABLE_THINKING=false` para que la
  respuesta sea directa y respete el saludo, el contenido y la despedida.
- **Embeddings de 512 tokens**: el modelo de embeddings trunca las entradas
  largas; las secciones del documento deben caber en ese límite.
- **Una pregunta por ejecución**: no hay conversación ni memoria entre preguntas.

## Pruebas

```bash
uv run pytest
uv run ruff check .
```

Las pruebas cubren el dominio, la recuperación, el caso de uso y el cliente con
una sesión HTTP simulada. **La evaluación de la calidad de las respuestas del
modelo queda pendiente**: hoy se prueba que la app funciona, no que responda
bien.

## Limitaciones

- Un solo documento.
- Sin conversación: cada pregunta es independiente.
- El prompt está en español y asume un documento en español.

## Licencia

MIT.
