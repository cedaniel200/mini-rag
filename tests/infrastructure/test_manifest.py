import json
from pathlib import Path

from mini_rag.domain.models import (
    EmbeddingIdentity,
    IndexedDocument,
    IndexRecord,
    IngestionStep,
)
from mini_rag.infrastructure.outbound.index.manifest import JsonManifest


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

    assert manifest.load() == _record()


def test_writes_documents_embedding_and_ingestion_pipeline(tmp_path: Path):
    manifest = JsonManifest(tmp_path / "index")

    manifest.save(_record())

    data = json.loads((tmp_path / "index" / "manifest.json").read_text(encoding="utf-8"))
    assert data == {
        "schema_version": 4,
        "embedding": {
            "provider": "nvidia",
            "model": "nvidia/embed",
            "dimension": 1024,
            "modalities": ["text"],
            "input_schema": "parts-v1",
        },
        "documents": [{"source": "documento.md", "digest": "hash-1"}],
        "ingestion_pipeline": [{"name": "chunker", "fingerprint": "size:1800:180"}],
    }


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
