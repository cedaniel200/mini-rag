import pytest

from mini_rag.domain.models import Answer, Citation
from mini_rag.infrastructure.inbound.cli import app as cli
from mini_rag.infrastructure.inbound.cli.app import sections_of


def _citation(section: str) -> Citation:
    return Citation(chunk_id="x", source="doc.md", section=section, text="texto", score=0.5)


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


class FakeStreamAsk:
    def stream(self, question):
        citation = _citation("Composición")
        return (citation,), iter(["Hola. ", "18 %. ", "Hasta luego."])


def _patch_streaming(monkeypatch, ask) -> None:
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "build_freshness_check", lambda settings: lambda: None)
    monkeypatch.setattr(cli, "build_ask", lambda settings: ask)


def test_stream_prints_tokens_and_sections(monkeypatch, capsys):
    _patch_streaming(monkeypatch, FakeStreamAsk())

    code = cli.main(["ask", "--stream", "¿Cuánta agua tiene la miel?"])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "Hola. 18 %. Hasta luego.\n\nSecciones consultadas: Composición\n"
    assert captured.err == ""


def test_stream_without_citations_prints_no_sections(monkeypatch, capsys):
    class NoCitationsAsk:
        def stream(self, question):
            return (), iter(["No aparece en el documento."])

    _patch_streaming(monkeypatch, NoCitationsAsk())

    code = cli.main(["ask", "--stream", "otra"])

    assert code == 0
    assert capsys.readouterr().out == "No aparece en el documento.\n"


def test_stream_reports_an_error_while_printing(monkeypatch, capsys):
    class FailingAsk:
        def stream(self, question):
            def tokens():
                yield "Hola"
                raise ValueError("fallo del modelo")

            return (), tokens()

    _patch_streaming(monkeypatch, FailingAsk())

    code = cli.main(["ask", "--stream", "pregunta"])

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == "Hola"
    assert captured.err == "Error: fallo del modelo\n"


def test_stream_prints_clean_markdown(monkeypatch, capsys):
    class MarkdownAsk:
        def stream(self, question):
            citation = _citation("Composición")
            return (citation,), iter(["**Ho", "la.**\n", "### Tít", "ulo\n`k", "6`"])

    _patch_streaming(monkeypatch, MarkdownAsk())

    code = cli.main(["ask", "--stream", "pregunta"])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "Hola.\nTítulo\nk6\n\nSecciones consultadas: Composición\n"


def test_ask_with_markdown_keeps_the_format(monkeypatch, capsys):
    class MarkdownAsk:
        def __call__(self, question):
            return Answer(text="### Título\n**Hola.**", citations=(_citation("Composición"),))

    _patch_streaming(monkeypatch, MarkdownAsk())

    code = cli.main(["ask", "--markdown", "pregunta"])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "### Título\n**Hola.**\n\nSecciones consultadas: Composición\n"


def test_stream_with_markdown_keeps_the_fragments(monkeypatch, capsys):
    class MarkdownStreamAsk:
        def stream(self, question):
            return (_citation("Composición"),), iter(["**Ho", "la.**"])

    _patch_streaming(monkeypatch, MarkdownStreamAsk())

    code = cli.main(["ask", "--stream", "--markdown", "pregunta"])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "**Hola.**\n\nSecciones consultadas: Composición\n"


def test_the_product_cli_has_no_ingest_command():
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ingest"])

    assert exit_info.value.code == 2
