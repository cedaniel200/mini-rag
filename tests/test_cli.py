from mini_rag.cli import sections_of, strip_markdown
from mini_rag.domain.models import Citation


def _citation(section: str) -> Citation:
    return Citation(chunk_id="x", section=section, text="texto", score=0.5)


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
