import pytest

from mini_rag.domain.models import (
    Answer,
    Chunk,
    Citation,
    ContentPart,
    EmbeddingIdentity,
    EmbeddingInput,
    MediaRef,
    RetrievedChunk,
    SimilarityMetric,
)


def _media(digest="abc123", kind="image", mime_type="image/png") -> MediaRef:
    return MediaRef(kind=kind, mime_type=mime_type, digest=digest)


def test_chunk_derives_a_stable_id():
    first = Chunk.from_text(source="doc.md", section="Uno", text="Texto.")
    second = Chunk.from_text(source="doc.md", section="Uno", text="Texto.")

    assert first.id == second.id
    assert len(first.id) == 16


def test_chunk_id_changes_with_the_text():
    first = Chunk.from_text(source="doc.md", section="Uno", text="Texto.")
    second = Chunk.from_text(source="doc.md", section="Uno", text="Texto!")

    assert first.id != second.id


def test_chunk_id_changes_with_the_source():
    first = Chunk.from_text(source="uno.md", section="Uno", text="Texto.")
    second = Chunk.from_text(source="dos.md", section="Uno", text="Texto.")

    assert first.id != second.id


def test_chunk_id_changes_with_the_page():
    first = Chunk.from_text(source="doc.pdf", section="Página 1", text="Texto.", page=1)
    second = Chunk.from_text(source="doc.pdf", section="Página 2", text="Texto.", page=2)

    assert first.id != second.id


def test_chunk_id_changes_with_the_media():
    first = Chunk(source="doc.pdf", section="Página 1", parts=(ContentPart.from_media(_media()),))
    second = Chunk(
        source="doc.pdf",
        section="Página 1",
        parts=(ContentPart.from_media(_media(digest="otro")),),
    )

    assert first.id != second.id


def test_chunk_keeps_text_and_media_parts_in_order():
    chunk = Chunk(
        source="doc.pdf",
        section="Página 1",
        parts=(ContentPart.from_text("Descripción."), ContentPart.from_media(_media())),
        page=1,
    )

    assert chunk.text == "Descripción."
    assert chunk.media == (_media(),)


def test_chunk_without_text_exposes_empty_text():
    chunk = Chunk(source="doc.pdf", section="Página 1", parts=(ContentPart.from_media(_media()),))

    assert chunk.text == ""


def test_chunk_rejects_an_empty_source():
    with pytest.raises(ValueError):
        Chunk.from_text(source="  ", section="Uno", text="Texto.")


def test_chunk_rejects_an_empty_section():
    with pytest.raises(ValueError):
        Chunk.from_text(source="doc.md", section="  ", text="Texto.")


def test_chunk_rejects_an_empty_text():
    with pytest.raises(ValueError):
        Chunk.from_text(source="doc.md", section="Uno", text="   ")


def test_chunk_rejects_no_parts():
    with pytest.raises(ValueError):
        Chunk(source="doc.md", section="Uno", parts=())


def test_chunk_rejects_a_page_below_one():
    with pytest.raises(ValueError):
        Chunk.from_text(source="doc.pdf", section="Página 0", text="Texto.", page=0)


def test_content_part_rejects_text_and_media_together():
    with pytest.raises(ValueError):
        ContentPart(text="Texto.", media=_media())


def test_content_part_rejects_neither_text_nor_media():
    with pytest.raises(ValueError):
        ContentPart()


def test_media_ref_rejects_empty_fields():
    with pytest.raises(ValueError):
        MediaRef(kind=" ", mime_type="image/png", digest="abc")
    with pytest.raises(ValueError):
        MediaRef(kind="image", mime_type=" ", digest="abc")
    with pytest.raises(ValueError):
        MediaRef(kind="image", mime_type="image/png", digest=" ")


def test_answer_keeps_its_citations():
    citation = Citation(
        chunk_id="a1b2c3", source="doc.md", section="Composición", text="18 %", score=0.83
    )

    answer = Answer(text="18 %", citations=(citation,))

    assert answer.citations == (citation,)
    assert answer.citations[0].score == 0.83


def test_answer_starts_without_citations():
    assert Answer(text="No aparece en el documento.").citations == ()


def test_answer_rejects_empty_text():
    with pytest.raises(ValueError):
        Answer(text=" ")


def test_citation_copies_a_retrieved_chunk():
    chunk = Chunk.from_text(source="doc.md", section="Uno", text="Texto.", page=2)

    citation = Citation.from_retrieved(RetrievedChunk(chunk=chunk, score=0.5))

    assert citation.chunk_id == chunk.id
    assert (citation.source, citation.section, citation.page) == ("doc.md", "Uno", 2)
    assert (citation.text, citation.score, citation.media) == ("Texto.", 0.5, ())


def test_citation_copies_the_media_of_the_chunk():
    media = _media()
    chunk = Chunk(source="doc.pdf", section="Página 1", parts=(ContentPart.from_media(media),))

    citation = Citation.from_retrieved(RetrievedChunk(chunk=chunk, score=0.5))

    assert citation.media == (media,)


def test_embedding_input_from_text_exposes_the_text():
    input = EmbeddingInput.from_text("Texto.")

    assert input.text == "Texto."
    assert input.media == ()


def test_embedding_input_from_chunk_copies_the_parts():
    chunk = Chunk.from_text(source="doc.md", section="Uno", text="Texto.")

    assert EmbeddingInput.from_chunk(chunk) == EmbeddingInput.from_text("Texto.")


def test_embedding_input_keeps_media():
    media = _media()
    input = EmbeddingInput(parts=(ContentPart.from_media(media),))

    assert input.text == ""
    assert input.media == (media,)


def test_embedding_input_rejects_no_parts():
    with pytest.raises(ValueError):
        EmbeddingInput(parts=())


def test_embedding_identity_records_capabilities():
    identity = EmbeddingIdentity("nvidia", "nvidia/embed")

    assert identity.modalities == ("text",)
    assert identity.input_schema == "parts-v1"
    assert identity.metric is SimilarityMetric.COSINE


def test_similarity_metric_parse_normalizes_the_value():
    assert SimilarityMetric.parse("  COSINE ") is SimilarityMetric.COSINE


def test_similarity_metric_parse_rejects_an_unsupported_value():
    with pytest.raises(ValueError) as error:
        SimilarityMetric.parse("dot")

    message = str(error.value)
    assert "dot" in message
    assert "cosine" in message


def test_embedding_identity_rejects_empty_modalities():
    with pytest.raises(ValueError):
        EmbeddingIdentity("nvidia", "nvidia/embed", modalities=())
