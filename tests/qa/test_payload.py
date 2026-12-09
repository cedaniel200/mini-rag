from mini_rag.domain.models import Answer, Citation
from mini_rag.qa.payload import SCHEMA, answer_payload, citation_payload, retrieve_payload


def _citation(score: float = 0.8299999) -> Citation:
    return Citation(chunk_id="a1b2", section="Composición", text="18 %", score=score)


def test_citation_payload_rounds_the_score():
    assert citation_payload(_citation())["score"] == 0.83


def test_answer_payload_has_the_documented_shape():
    answer = Answer(text="Hola.", citations=(_citation(),))

    payload = answer_payload("pregunta", answer, "nvidia/modelo")

    assert payload == {
        "schema": 1,
        "question": "pregunta",
        "answer": "Hola.",
        "model": "nvidia/modelo",
        "citations": [
            {"id": "a1b2", "section": "Composición", "text": "18 %", "score": 0.83},
        ],
    }


def test_retrieve_payload_has_no_answer():
    payload = retrieve_payload("pregunta", (_citation(),))

    assert set(payload) == {"schema", "question", "citations"}
    assert payload["schema"] == SCHEMA
