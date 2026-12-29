from mini_rag.domain.models import Answer, Citation, MediaRef
from mini_rag.qa.payload import SCHEMA, answer_payload, citation_payload, retrieve_payload


def _citation(score: float = 0.8299999) -> Citation:
    return Citation(
        chunk_id="a1b2",
        source="documento.md",
        section="Composición",
        text="18 %",
        score=score,
        page=2,
        media=(MediaRef(kind="image", mime_type="image/png", digest="abc", name="foto.png"),),
    )


def test_citation_payload_rounds_the_score():
    assert citation_payload(_citation())["score"] == 0.83


def test_citation_payload_keeps_source_page_and_media():
    payload = citation_payload(_citation())

    assert payload["source"] == "documento.md"
    assert payload["page"] == 2
    assert payload["media"] == [
        {"kind": "image", "mime_type": "image/png", "digest": "abc", "name": "foto.png"}
    ]


def test_answer_payload_has_the_documented_shape():
    answer = Answer(text="Hola.", citations=(_citation(),))

    payload = answer_payload("pregunta", answer, "nvidia/modelo")

    assert payload == {
        "schema": 2,
        "question": "pregunta",
        "answer": "Hola.",
        "model": "nvidia/modelo",
        "citations": [
            {
                "id": "a1b2",
                "source": "documento.md",
                "section": "Composición",
                "page": 2,
                "text": "18 %",
                "media": [
                    {"kind": "image", "mime_type": "image/png", "digest": "abc", "name": "foto.png"}
                ],
                "score": 0.83,
            },
        ],
    }


def test_retrieve_payload_has_no_answer():
    payload = retrieve_payload("pregunta", (_citation(),))

    assert set(payload) == {"schema", "question", "citations"}
    assert payload["schema"] == SCHEMA
