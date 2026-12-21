from mini_rag.domain.models import Block
from mini_rag.infrastructure.document.chunkers import BlocksChunker


def test_blocks_chunker_returns_one_chunk_per_block():
    blocks = [Block.from_text("Uno", "Texto uno."), Block.from_text("Dos", "Texto dos.", page=2)]

    chunks = BlocksChunker().chunk("doc.pdf", blocks)

    assert [(chunk.section, chunk.text, chunk.page) for chunk in chunks] == [
        ("Uno", "Texto uno.", None),
        ("Dos", "Texto dos.", 2),
    ]
    assert all(chunk.source == "doc.pdf" for chunk in chunks)
    assert BlocksChunker().fingerprint() == "blocks"
