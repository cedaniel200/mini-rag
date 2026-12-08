from mini_rag.cli import strip_markdown


def test_strips_bold_and_inline_code():
    assert strip_markdown("**18 %** y `k6`") == "18 % y k6"


def test_strips_heading_markers():
    assert strip_markdown("### Respuesta") == "Respuesta"


def test_keeps_plain_text():
    assert strip_markdown("Hola. Hasta luego.") == "Hola. Hasta luego."
