from mini_rag.domain.models import Chunk, ContentPart, MediaRef
from mini_rag.infrastructure.outbound.index.codec import chunk_from_record, chunk_to_record


def test_round_trips_a_text_chunk_with_page():
    chunk = Chunk.from_text(source="doc.pdf", section="Página 2", text="Texto.", page=2)

    assert chunk_from_record(chunk_to_record(chunk)) == chunk


def test_round_trips_media_parts():
    media = MediaRef(kind="image", mime_type="image/png", digest="abc", name="foto.png")
    chunk = Chunk(
        source="doc.pdf",
        section="Página 1",
        parts=(ContentPart.from_text("Descripción."), ContentPart.from_media(media)),
        page=1,
    )

    restored = chunk_from_record(chunk_to_record(chunk))

    assert restored == chunk
    assert restored.id == chunk.id
