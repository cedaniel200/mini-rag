import pytest

from mini_rag import cli
from mini_rag.cli import sections_of, strip_markdown
from mini_rag.domain.models import Citation


def _citation(section: str) -> Citation:
    return Citation(chunk_id="x", source="doc.md", section=section, text="texto", score=0.5)


def test_strips_bold_and_inline_code():
    assert strip_markdown("**18 %** y `k6`") == "18 % y k6"


def test_strips_heading_markers():
    assert strip_markdown("### Respuesta") == "Respuesta"


def test_keeps_plain_text():
    assert strip_markdown("Hola. Hasta luego.") == "Hola. Hasta luego."


def test_sections_drops_repeats_and_keeps_the_order():
    citations = [_citation("Composición"), _citation("Datos"), _citation("Composición")]

    assert sections_of(citations) == ("Composición", "Datos")


def test_sections_is_empty_without_citations():
    assert sections_of([]) == ()


@pytest.mark.parametrize("flag", ["--json", "--trace"])
def test_ask_has_no_flag_for_the_trace(flag):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ask", flag, "pregunta"])

    assert exit_info.value.code == 2


def test_the_product_cli_has_no_trace_command():
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["trace", "pregunta"])

    assert exit_info.value.code == 2
