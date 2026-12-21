import json

from mini_rag.domain.errors import StaleIndexError
from mini_rag.domain.models import Citation
from mini_rag.qa import retrieve


def test_prints_only_the_citations(monkeypatch, capsys):
    citation = Citation(
        chunk_id="a1b2", source="doc.md", section="Composición", text="18 %", score=0.9
    )
    monkeypatch.setattr(retrieve, "build_freshness_check", lambda settings: lambda: None)
    monkeypatch.setattr(retrieve, "build_retrieve", lambda settings: lambda question: (citation,))

    code = retrieve.main(["pregunta"])

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["citations"][0]["score"] == 0.9
    assert "answer" not in payload


def test_reports_a_stale_index_on_stderr(monkeypatch, capsys):
    def stale(settings):
        raise StaleIndexError("el índice no corresponde al documento")

    monkeypatch.setattr(retrieve, "build_freshness_check", stale)

    code = retrieve.main(["pregunta"])

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "ingest" in captured.err
