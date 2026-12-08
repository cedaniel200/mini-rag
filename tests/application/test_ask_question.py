import pytest

from mini_rag.application.ask_question import AskQuestion
from mini_rag.domain.models import Chunk
from mini_rag.infrastructure.index.numpy_index import NumpyIndex


class FakeEmbedder:
    def embed(self, texts, input_type="query"):
        return [[1.0, 0.0] for _ in texts]


class FakeModel:
    def __init__(self):
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return "Hola. La miel tiene 18 % de agua. Hasta luego."


def _build(top_k: int = 1) -> tuple[AskQuestion, FakeModel]:
    index = NumpyIndex()
    index.replace(
        [Chunk(source="doc.md", section="Composición", text="La miel tiene 18 % de agua.")],
        [[1.0, 0.0]],
    )
    model = FakeModel()
    return AskQuestion(index=index, embedder=FakeEmbedder(), model=model, top_k=top_k), model


def test_returns_the_model_answer_and_the_sources():
    app, _ = _build()

    answer = app("¿Cuánta agua tiene la miel?")

    assert answer.text.startswith("Hola.")
    assert answer.sources == ("Composición",)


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
    assert answer.sources == ()
    assert model.prompts == []


def test_rejects_an_empty_question():
    app, _ = _build()

    with pytest.raises(ValueError):
        app("   ")
