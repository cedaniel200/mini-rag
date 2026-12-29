from mini_rag.infrastructure.presentation.markdown import strip_markdown, strip_markdown_stream


def test_strips_bold_and_inline_code():
    assert strip_markdown("**18 %** y `k6`") == "18 % y k6"


def test_strips_heading_markers():
    assert strip_markdown("### Respuesta") == "Respuesta"


def test_keeps_plain_text():
    assert strip_markdown("Hola. Hasta luego.") == "Hola. Hasta luego."


def test_stream_filter_matches_strip_markdown_for_any_split():
    text = "### Título\nHola **mundo** y `código`.\n## Otro\n**a * b** fin\n"
    expected = strip_markdown(text)

    assert "".join(strip_markdown_stream(list(text))) == expected
    for cut in range(len(text) + 1):
        chunks = [text[:cut], text[cut:]]
        assert "".join(strip_markdown_stream(chunks)) == expected


def test_stream_filter_handles_an_unclosed_bold_marker():
    assert "".join(strip_markdown_stream(["**Hola"])) == "Hola"
