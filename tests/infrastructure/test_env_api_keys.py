import pytest

from mini_rag.infrastructure.outbound.auth.env_api_keys import EnvApiKeys


def test_from_env_reads_comma_separated_keys(monkeypatch):
    monkeypatch.setenv("MINI_RAG_HTTP_API_KEY", " uno, dos , ,tres ")

    verifier = EnvApiKeys.from_env()

    assert verifier.keys == ("uno", "dos", "tres")


def test_from_env_requires_at_least_one_key(monkeypatch):
    monkeypatch.delenv("MINI_RAG_HTTP_API_KEY", raising=False)

    with pytest.raises(ValueError, match="MINI_RAG_HTTP_API_KEY"):
        EnvApiKeys.from_env()


def test_from_env_rejects_blank_keys(monkeypatch):
    monkeypatch.setenv("MINI_RAG_HTTP_API_KEY", " , , ")

    with pytest.raises(ValueError, match="MINI_RAG_HTTP_API_KEY"):
        EnvApiKeys.from_env()


def test_rejects_empty_keys():
    with pytest.raises(ValueError, match="MINI_RAG_HTTP_API_KEY"):
        EnvApiKeys(keys=())


def test_verify_accepts_valid_and_rejects_invalid_tokens():
    verifier = EnvApiKeys(keys=("clave",))

    assert verifier.verify("clave") is True
    assert verifier.verify("otra") is False
    assert verifier.verify("") is False


def test_verify_accepts_any_of_several_keys_for_rotation():
    verifier = EnvApiKeys(keys=("vieja", "nueva"))

    assert verifier.verify("vieja") is True
    assert verifier.verify("nueva") is True
    assert verifier.verify("otra") is False


def test_verify_checks_all_keys_without_short_circuiting(monkeypatch):
    comparisons: list[tuple[bytes, bytes]] = []

    def fake_compare_digest(left: bytes, right: bytes) -> bool:
        comparisons.append((left, right))
        return left == right

    monkeypatch.setattr(
        "mini_rag.infrastructure.outbound.auth.env_api_keys.secrets.compare_digest",
        fake_compare_digest,
    )
    verifier = EnvApiKeys(keys=("primera", "segunda", "tercera"))

    assert verifier.verify("primera") is True
    assert comparisons == [
        (b"primera", b"primera"),
        (b"primera", b"segunda"),
        (b"primera", b"tercera"),
    ]
