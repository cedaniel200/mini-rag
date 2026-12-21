import json

from mini_rag.domain.errors import StaleIndexError
from mini_rag.domain.models import Answer, Citation
from mini_rag.qa import trace


def _answer() -> Answer:
    citation = Citation(
        chunk_id="a1b2", source="doc.md", section="Composición", text="18 %", score=1.0
    )
    return Answer(text="Hola. 18 %.", citations=(citation,))


def test_prints_a_single_json_object(monkeypatch, capsys):
    monkeypatch.setattr(trace, "build_freshness_check", lambda settings: lambda: None)
    monkeypatch.setattr(trace, "build_ask", lambda settings: lambda question: _answer())

    code = trace.main(["¿Cuánta", "agua", "tiene", "la", "miel?"])

    out = capsys.readouterr().out
    payload = json.loads(out)
    assert code == 0
    assert out.count("\n") == 1
    assert payload["question"] == "¿Cuánta agua tiene la miel?"
    assert payload["answer"] == "Hola. 18 %."
    assert payload["citations"][0]["section"] == "Composición"


def test_reports_a_stale_index_on_stderr(monkeypatch, capsys):
    def stale(settings):
        raise StaleIndexError("el índice no corresponde al documento")

    monkeypatch.setattr(trace, "build_freshness_check", stale)

    code = trace.main(["pregunta"])

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "ingest" in captured.err
