
"""Proveedor simulado para validar el flujo de evaluación de Promptfoo.

IMPORTANTE:
Este proveedor no ejecuta el modelo ni consulta el índice RAG.
Se utiliza únicamente para comprobar la configuración y las aserciones.
"""


def call_api(prompt, options, context):
    query = context.get("vars", {}).get("query", "").strip().casefold()

    if "capital de francia" in query:
        answer = (
            "Hola. [SIMULACIÓN LOCAL] Esa pregunta no trata sobre "
            "el contenido del documento. Por favor, reformula tu pregunta. "
            "Hasta luego."
        )

    elif "curar heridas" in query:
        answer = (
            "Hola. [SIMULACIÓN LOCAL] No aparece en el documento "
            "información sobre el uso de la miel para curar heridas. "
            "Hasta luego."
        )

    else:
        answer = (
            "Hola. [SIMULACIÓN LOCAL] La miel es un alimento natural "
            "producido por las abejas a partir del néctar de las flores. "
            "Hasta luego."
        )

    return {"output": answer}
