import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "prepare_practice.py"


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _init_repo(repo: Path) -> Path:
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "app.py").write_text("print('hola')\n", encoding="utf-8")
    _commit(repo, "init")
    return repo


def _commit(repo: Path, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)


def _run(directory: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=directory,
        capture_output=True,
        text=True,
    )


def _branch(repo: Path) -> str:
    return _git(repo, "branch", "--show-current")


def _commits(repo: Path) -> list[str]:
    return _git(repo, "log", "--oneline").splitlines()


def _add_evals(repo: Path) -> None:
    evals = repo / "evals"
    evals.mkdir()
    (evals / "promptfooconfig.yaml").write_text("prompts: []\n", encoding="utf-8")


def _add_workflow(repo: Path) -> Path:
    workflows = repo / ".github" / "workflows"
    workflows.mkdir(parents=True)
    workflow = workflows / "eval.yml"
    workflow.write_text("name: Eval\n", encoding="utf-8")
    return workflows


def test_without_eval_files_creates_the_branch_anyway(tmp_path: Path):
    repo = _init_repo(tmp_path)

    result = _run(repo)

    assert result.returncode == 0
    assert _branch(repo) == "practice"
    assert "no había evaluaciones" in result.stdout.lower()
    assert len(_commits(repo)) == 1


def test_removes_only_the_evals_folder(tmp_path: Path):
    repo = _init_repo(tmp_path)
    _add_evals(repo)
    _commit(repo, "evals")

    result = _run(repo)

    assert result.returncode == 0
    assert not (repo / "evals").exists()
    assert (repo / "app.py").exists()
    assert len(_commits(repo)) == 3


def test_renames_only_the_workflow(tmp_path: Path):
    repo = _init_repo(tmp_path)
    workflows = _add_workflow(repo)
    _commit(repo, "workflow")

    result = _run(repo)

    assert result.returncode == 0
    assert not (workflows / "eval.yml").exists()
    assert (workflows / "eval.yml.example").exists()


def test_removes_both(tmp_path: Path):
    repo = _init_repo(tmp_path)
    _add_evals(repo)
    workflows = _add_workflow(repo)
    _commit(repo, "evals y workflow")

    result = _run(repo)

    assert result.returncode == 0
    assert not (repo / "evals").exists()
    assert not (workflows / "eval.yml").exists()
    assert (workflows / "eval.yml.example").exists()


def test_refuses_a_dirty_tree(tmp_path: Path):
    repo = _init_repo(tmp_path)
    before = _branch(repo)
    (repo / "app.py").write_text("cambio\n", encoding="utf-8")

    result = _run(repo)

    assert result.returncode == 1
    assert "no está limpio" in result.stderr
    assert _branch(repo) == before


def test_second_run_reuses_the_branch(tmp_path: Path):
    repo = _init_repo(tmp_path)
    _run(repo)

    result = _run(repo)

    assert result.returncode == 0
    assert "ya existía" in result.stdout
    assert _branch(repo) == "practice"


def test_without_git_removes_evals_and_renames_the_workflow(tmp_path: Path):
    (tmp_path / "app.py").write_text("print('hola')\n", encoding="utf-8")
    _add_evals(tmp_path)
    workflows = _add_workflow(tmp_path)

    result = _run(tmp_path)

    assert result.returncode == 0
    assert not (tmp_path / "evals").exists()
    assert not (workflows / "eval.yml").exists()
    assert (workflows / "eval.yml.example").exists()
    assert "sin crear rama" in result.stdout
    assert not (tmp_path / ".git").exists()


def test_without_git_and_without_eval_files_does_not_fail(tmp_path: Path):
    result = _run(tmp_path)

    assert result.returncode == 0
    assert "no había evaluaciones" in result.stdout.lower()


def test_without_git_refuses_push_and_changes_nothing(tmp_path: Path):
    _add_evals(tmp_path)

    result = _run(tmp_path, "--push")

    assert result.returncode == 1
    assert "no hay rama que publicar" in result.stderr
    assert (tmp_path / "evals").exists()
