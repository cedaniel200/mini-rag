from pathlib import Path

from mini_rag.infrastructure.index.manifest import JsonManifest


def test_returns_none_without_a_manifest(tmp_path: Path):
    assert JsonManifest(tmp_path / "index").digest() is None


def test_saves_and_reads_the_digest(tmp_path: Path):
    manifest = JsonManifest(tmp_path / "index")

    manifest.save("hash-1")

    assert manifest.digest() == "hash-1"
