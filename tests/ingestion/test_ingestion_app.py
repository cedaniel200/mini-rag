from mini_rag.infrastructure.inbound.ingestion import app as ingest_app


def _patch(monkeypatch, result) -> None:
    monkeypatch.setattr(ingest_app, "load_dotenv", lambda: None)
    if isinstance(result, Exception):

        def failing(settings):
            raise result

        monkeypatch.setattr(ingest_app, "build_ingest", failing)
    else:
        monkeypatch.setattr(ingest_app, "build_ingest", lambda settings: lambda: result)


def test_indexes_and_reports_the_count(monkeypatch, capsys):
    _patch(monkeypatch, 3)

    code = ingest_app.main()

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "3 fragmentos indexados.\n"
    assert captured.err == ""


def test_reports_when_the_index_was_up_to_date(monkeypatch, capsys):
    _patch(monkeypatch, 0)

    code = ingest_app.main()

    assert code == 0
    assert capsys.readouterr().out == "El índice ya estaba al día.\n"


def test_reports_configuration_errors(monkeypatch, capsys):
    _patch(monkeypatch, ValueError("falta la clave"))

    code = ingest_app.main()

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err == "Error: falta la clave\n"
