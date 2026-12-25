import json
from pathlib import Path

import pytest

from mini_rag.domain.models import (
    EmbeddingIdentity,
    IndexedDocument,
    IndexRecord,
    IngestionStep,
    SimilarityMetric,
)
from mini_rag.infrastructure.outbound.index.manifest import JsonManifest, _record_from


def _record() -> IndexRecord:
    return IndexRecord(
        embedding=EmbeddingIdentity(provider="nvidia", model="nvidia/embed"),
        dimension=1024,
        documents=(IndexedDocument(source="documento.md", digest="hash-1"),),
        ingestion_pipeline=(IngestionStep(name="chunker", fingerprint="size:1800:180"),),
    )


def test_returns_none_without_a_manifest(tmp_path: Path):
    assert JsonManifest(tmp_path / "index").load() is None


def test_saves_and_reads_the_record(tmp_path: Path):
    manifest = JsonManifest(tmp_path / "index")

    manifest.save(_record())

    loaded = manifest.load()
    assert loaded == _record()
    assert loaded is not None
    assert loaded.embedding.metric is SimilarityMetric.COSINE


def test_writes_documents_embedding_and_ingestion_pipeline(tmp_path: Path):
    manifest = JsonManifest(tmp_path / "index")

    manifest.save(_record())

    data = json.loads((tmp_path / "index" / "manifest.json").read_text(encoding="utf-8"))
    assert data == {
        "schema_version": 5,
        "embedding": {
            "provider": "nvidia",
            "model": "nvidia/embed",
            "dimension": 1024,
            "modalities": ["text"],
            "input_schema": "parts-v1",
            "metric": "cosine",
        },
        "documents": [{"source": "documento.md", "digest": "hash-1"}],
        "ingestion_pipeline": [{"name": "chunker", "fingerprint": "size:1800:180"}],
    }


def test_rejects_an_unknown_metric_with_a_clear_error(tmp_path: Path):
    data = {
        "schema_version": 5,
        "embedding": {
            "provider": "nvidia",
            "model": "nvidia/embed",
            "dimension": 1024,
            "modalities": ["text"],
            "input_schema": "parts-v1",
            "metric": "dot",
        },
        "documents": [],
        "ingestion_pipeline": [],
    }

    with pytest.raises(ValueError) as error:
        _record_from(data)

    message = str(error.value)
    assert "cosine" in message
    assert "dot" in message


def test_treats_a_manifest_with_an_unknown_metric_as_missing(tmp_path: Path):
    folder = tmp_path / "index"
    folder.mkdir()
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 5,
                "embedding": {
                    "provider": "nvidia",
                    "model": "nvidia/embed",
                    "dimension": 1024,
                    "modalities": ["text"],
                    "input_schema": "parts-v1",
                    "metric": "dot",
                },
                "documents": [],
                "ingestion_pipeline": [],
            }
        ),
        encoding="utf-8",
    )

    assert JsonManifest(folder).load() is None


def test_treats_a_legacy_manifest_as_missing(tmp_path: Path):
    folder = tmp_path / "index"
    folder.mkdir()
    (folder / "manifest.json").write_text('{"digest": "hash-1"}', encoding="utf-8")

    assert JsonManifest(folder).load() is None


def test_treats_a_manifest_from_another_schema_as_missing(tmp_path: Path):
    folder = tmp_path / "index"
    folder.mkdir()
    (folder / "manifest.json").write_text(
        '{"schema_version": 3, "embedding": {}, "documents": []}', encoding="utf-8"
    )

    assert JsonManifest(folder).load() is None


def test_treats_a_broken_manifest_as_missing(tmp_path: Path):
    folder = tmp_path / "index"
    folder.mkdir()
    (folder / "manifest.json").write_text("{", encoding="utf-8")

    assert JsonManifest(folder).load() is None
