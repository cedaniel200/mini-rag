import pytest

from mini_rag.application.ask_question import AskQuestion
from mini_rag.domain.models import Chunk
from mini_rag.infrastructure.outbound.index.numpy_index import NumpyIndex


class FakeEmbedder:
    def embed_documents(self, inputs):
        return [[1.0, 0.0] for _ in inputs]

    def embed_query(self, input):
        return [1.0, 0.0]


class FakeModel:
    def __init__(self):
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return "Hola. La miel tiene 18 % de agua. Hasta luego."

    def stream(self, prompt):
        self.prompts.append(prompt)
        yield "Hola. "
        yield "La miel tiene 18 % de agua. "
        yield "Hasta luego."


def _build(top_k: int = 1) -> tuple[AskQuestion, FakeModel]:
    index = NumpyIndex()
    index.replace(
        [
            Chunk.from_text(
                source="doc.md", section="Composición", text="La miel tiene 18 % de agua."
            )
        ],
        [[1.0, 0.0]],
    )
    model = FakeModel()
    return AskQuestion(index=index, embedder=FakeEmbedder(), model=model, top_k=top_k), model


def test_returns_the_answer_with_its_citations():
    app, _ = _build()

    answer = app("¿Cuánta agua tiene la miel?")

    assert answer.text.startswith("Hola.")
    citation = answer.citations[0]
    assert citation.section == "Composición"
    assert citation.text == "La miel tiene 18 % de agua."
    assert (
        citation.chunk_id
        == Chunk.from_text(
            source="doc.md", section="Composición", text="La miel tiene 18 % de agua."
        ).id
    )
    assert citation.score == pytest.approx(1.0)


def test_orders_the_citations_by_similarity():
    index = NumpyIndex()
    index.replace(
        [
            Chunk.from_text(source="doc.md", section="Composición", text="18 % de agua."),
            Chunk.from_text(source="doc.md", section="Datos", text="320 variedades."),
        ],
        [[1.0, 0.0], [0.0, 1.0]],
    )
    app = AskQuestion(index=index, embedder=FakeEmbedder(), model=FakeModel(), top_k=2)

    answer = app("¿Cuánta agua tiene la miel?")

    assert [citation.section for citation in answer.citations] == ["Composición", "Datos"]
    assert answer.citations[0].score > answer.citations[1].score


def test_sends_the_retrieved_section_in_the_prompt():
    app, model = _build()

    app("¿Cuánta agua tiene la miel?")

    assert "La miel tiene 18 % de agua." in model.prompts[0]
    assert "¿Cuánta agua tiene la miel?" in model.prompts[0]


def test_includes_the_answer_rules_in_the_prompt():
    app, model = _build()

    app("pregunta")

    assert "No aparece en el documento." in model.prompts[0]
    assert "dos o tres frases" in model.prompts[0]


def test_without_chunks_answers_without_calling_the_model():
    model = FakeModel()
    app = AskQuestion(index=NumpyIndex(), embedder=FakeEmbedder(), model=model)

    answer = app("¿Cuánta agua tiene la miel?")

    assert answer.text == "No aparece en el documento."
    assert answer.citations == ()
    assert model.prompts == []


def test_rejects_an_empty_question():
    app, _ = _build()

    with pytest.raises(ValueError):
        app("   ")


def test_stream_returns_the_citations_and_the_model_chunks():
    app, model = _build()

    citations, chunks = app.stream("¿Cuánta agua tiene la miel?")

    assert "".join(chunks) == "Hola. La miel tiene 18 % de agua. Hasta luego."
    assert citations[0].section == "Composición"
    assert "La miel tiene 18 % de agua." in model.prompts[0]


def test_stream_without_chunks_returns_no_answer():
    model = FakeModel()
    app = AskQuestion(index=NumpyIndex(), embedder=FakeEmbedder(), model=model)

    citations, chunks = app.stream("¿Cuánta agua tiene la miel?")

    assert citations == ()
    assert list(chunks) == ["No aparece en el documento."]
    assert model.prompts == []


def test_stream_rejects_an_empty_question():
    app, _ = _build()

    with pytest.raises(ValueError):
        app.stream("   ")
