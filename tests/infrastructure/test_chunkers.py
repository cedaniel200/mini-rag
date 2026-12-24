import pytest

from mini_rag.domain.models import Block, ContentPart, MediaRef
from mini_rag.infrastructure.outbound.document.chunkers import (
    BlocksChunker,
    SizeLimitedChunker,
    build_chunker,
)
from mini_rag.infrastructure.outbound.document.config import ChunkerConfig


def test_blocks_chunker_returns_one_chunk_per_block():
    blocks = [Block.from_text("Uno", "Texto uno."), Block.from_text("Dos", "Texto dos.", page=2)]

    chunks = BlocksChunker().chunk("doc.pdf", blocks)

    assert [(chunk.section, chunk.text, chunk.page) for chunk in chunks] == [
        ("Uno", "Texto uno.", None),
        ("Dos", "Texto dos.", 2),
    ]
    assert all(chunk.source == "doc.pdf" for chunk in chunks)
    assert BlocksChunker().fingerprint() == "blocks"


def test_size_chunker_keeps_short_blocks_whole():
    blocks = [Block.from_text("Uno", "Texto corto.", page=1)]

    chunks = SizeLimitedChunker(20, 5).chunk("doc.pdf", blocks)

    assert len(chunks) == 1
    assert chunks[0].text == "Texto corto."
    assert chunks[0].page == 1


def test_size_chunker_splits_long_blocks_with_overlap():
    blocks = [Block.from_text("Uno", "abcdefghij", page=3)]

    chunks = SizeLimitedChunker(4, 2).chunk("doc.pdf", blocks)

    assert [chunk.text for chunk in chunks] == ["abcd", "cdef", "efgh", "ghij"]
    assert all(chunk.section == "Uno" and chunk.page == 3 for chunk in chunks)


def test_size_chunker_keeps_blocks_with_media_whole():
    media = MediaRef(kind="image", mime_type="image/png", digest="abc")
    block = Block(
        section="Página 1",
        parts=(ContentPart.from_text("abcdefghij"), ContentPart.from_media(media)),
        page=1,
    )

    chunks = SizeLimitedChunker(4, 1).chunk("doc.pdf", [block])

    assert len(chunks) == 1
    assert chunks[0].parts == block.parts


def test_size_chunker_fingerprint_includes_its_config():
    assert SizeLimitedChunker(1800, 180).fingerprint() == "size:1800:180"


@pytest.mark.parametrize(("max_chars", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_size_chunker_rejects_invalid_config(max_chars, overlap):
    with pytest.raises(ValueError):
        SizeLimitedChunker(max_chars, overlap)


def test_build_chunker_picks_the_requested_strategy():
    assert isinstance(build_chunker(ChunkerConfig(strategy="blocks")), BlocksChunker)
    assert isinstance(build_chunker(ChunkerConfig(strategy="size")), SizeLimitedChunker)


def test_build_chunker_rejects_an_unknown_strategy():
    with pytest.raises(ValueError, match="blocks"):
        build_chunker(ChunkerConfig(strategy="otro"))
