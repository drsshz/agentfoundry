import json
import signal
import subprocess
from pathlib import Path
from typing import cast

import pytest

from agentfoundry import coding
from agentfoundry.settings import Settings
from agentfoundry.workspaces import Workspace, list_workspaces


def _git(directory: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True)


def _repository(root: Path, files: dict[str, str]) -> tuple[Path, Settings, str]:
    authorized = root / "authorized"
    project = authorized / "fixture"
    project.mkdir(parents=True)
    for relative, content in files.items():
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(project, "init", "-q", "-b", "main")
    _git(project, "add", "-A")
    subprocess.run(
        [
            "git",
            "-C",
            str(project),
            "-c",
            "user.name=AgentFoundry",
            "-c",
            "user.email=agentfoundry@example.invalid",
            "commit",
            "-qm",
            "baseline",
        ],
        check=True,
    )
    settings = Settings(workspace_root=authorized)
    workspace = list_workspaces(settings)[0]
    return project, settings, workspace.id


def _apply(proposal: coding.PatchProposal, settings: Settings) -> None:
    coding.apply_patch(
        proposal["patch"],
        settings,
        workspace_id=proposal["workspace_id"],
        workspace_name=proposal["workspace_name"],
        expected_identity=proposal["workspace_identity"],
        context_files=proposal["context_files"],
        context_hashes=proposal["context_hashes"],
        context_modes=proposal["context_modes"],
        affected_files=proposal["affected_files"],
        base_hashes=proposal["base_hashes"],
        base_modes=proposal["base_modes"],
    )


def test_aider_model_settings_and_explicit_context_are_bounded(tmp_path: Path) -> None:
    settings = Settings(
        ollama_num_threads=3,
        coding_context_tokens=4096,
        coding_max_generation_tokens=128,
    )
    path = tmp_path / "model-settings.json"
    command = coding._aider_command(  # pyright: ignore[reportPrivateUsage]
        tmp_path,
        tmp_path,
        path,
        "edit both files",
        settings,
        ["src/a.py", "src/b.py"],
    )
    config = json.loads(path.read_text())
    assert config[0]["extra_params"] == {
        "num_ctx": 4096,
        "num_predict": 128,
        "num_thread": 3,
    }
    assert command[-2:] == ["src/a.py", "src/b.py"]
    assert command[command.index("--map-tokens") + 1] == "0"


def test_proposes_and_applies_multi_file_patch_without_losing_dirty_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path,
        {
            "src/a.py": "def alpha():\n    return 1\n",
            "src/b.py": "def beta():\n    return 2\n",
            "src/unselected.py": "before\n",
            ".env": "PRIVATE_TOKEN=do-not-copy\n",
        },
    )
    a = project / "src/a.py"
    b = project / "src/b.py"
    unselected = project / "src/unselected.py"
    a.write_text("def alpha():\n    return 10  # user's work\n", encoding="utf-8")
    unselected.write_text("uncommitted and untouched\n", encoding="utf-8")
    original_a, original_b = a.read_bytes(), b.read_bytes()
    captured: dict[str, object] = {}

    def generate(command: list[str], directory: Path, _home: Path, _settings: Settings) -> str:
        captured["files"] = sorted(
            path.relative_to(directory).as_posix()
            for path in directory.rglob("*")
            if path.is_file() and ".git" not in path.relative_to(directory).parts
        )
        captured["command"] = command
        assert not (directory / ".env").exists()
        (directory / "src/a.py").write_text(
            "def alpha():\n    return 11  # proposed\n", encoding="utf-8"
        )
        (directory / "src/b.py").write_text(
            "def beta():\n    return 22  # proposed\n", encoding="utf-8"
        )
        return "Tokens: 20 sent, 15 received"

    monkeypatch.setattr(coding, "_run_aider", generate)
    proposal = coding.propose_patch(
        "Update both functions",
        settings,
        workspace_id,
        ["src/a.py", "src/b.py"],
    )

    assert proposal["affected_files"] == ["src/a.py", "src/b.py"]
    assert captured["files"] == ["src/a.py", "src/b.py"]
    assert captured["command"][-2:] == ["src/a.py", "src/b.py"]
    assert "diff --git a/src/a.py b/src/a.py" in proposal["patch"]
    assert "diff --git a/src/b.py b/src/b.py" in proposal["patch"]
    assert a.read_bytes() == original_a
    assert b.read_bytes() == original_b
    assert unselected.read_text() == "uncommitted and untouched\n"

    _apply(proposal, settings)

    assert "return 11" in a.read_text()
    assert "return 22" in b.read_text()
    assert unselected.read_text() == "uncommitted and untouched\n"
    assert _git(project, "rev-parse", "HEAD").strip()
    assert "uncommitted and untouched" in _git(project, "diff", "--", "src/unselected.py")


def test_new_files_are_supported_but_conflicts_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path, {"src/main.py": "def main():\n    return 1\n"}
    )

    def generate(_command: list[str], directory: Path, _home: Path, _settings: Settings) -> str:
        (directory / "src/new.py").write_text("def helper():\n    return 2\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    proposal = coding.propose_patch("Add a helper", settings, workspace_id, ["src/main.py"])
    assert proposal["base_hashes"]["src/new.py"] is None
    assert "new file mode 100644" in proposal["patch"]
    (project / "src/new.py").write_text("created by the user\n", encoding="utf-8")
    with pytest.raises(ValueError, match="now exists"):
        _apply(proposal, settings)
    assert (project / "src/new.py").read_text() == "created by the user\n"


def test_greenfield_proposal_needs_no_context_and_copies_no_workspace_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path, {"private.py": "must not be copied\n"}
    )

    def generate(command: list[str], directory: Path, _home: Path, _settings: Settings) -> str:
        assert not (directory / "private.py").exists()
        assert command[-1:] != ["private.py"]
        (directory / "hello_fast_api.py").write_text(
            "from fastapi import FastAPI\n\napp = FastAPI()\n", encoding="utf-8"
        )
        (directory / "hello_fast_api.py").chmod(0o755)
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    proposal = coding.propose_patch(
        "Create a FastAPI hello world API in hello_fast_api.py", settings, workspace_id, []
    )
    assert proposal["context_files"] == []
    assert proposal["affected_files"] == ["hello_fast_api.py"]
    assert proposal["base_hashes"] == {"hello_fast_api.py": None}
    assert not (project / "hello_fast_api.py").exists()


@pytest.mark.parametrize("unsafe_path", [".env", "existing.py"])
def test_greenfield_proposal_rejects_sensitive_or_conflicting_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unsafe_path: str
) -> None:
    _project, settings, workspace_id = _repository(
        tmp_path, {"existing.py": "user data\n"}
    )

    def generate(_command: list[str], directory: Path, *_rest: object) -> str:
        target = directory / unsafe_path
        target.write_text("proposed\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    with pytest.raises(ValueError):
        coding.propose_patch("Create a file", settings, workspace_id, [])


def test_greenfield_proposal_rejects_symlink_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path, {"existing.py": "user data\n"}
    )

    def generate(_command: list[str], directory: Path, *_rest: object) -> str:
        (directory / "escape.py").symlink_to(project / "existing.py")
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    with pytest.raises(ValueError, match="symbolic link"):
        coding.propose_patch("Create a file", settings, workspace_id, [])


def test_new_files_apply_and_are_rejected_if_the_path_becomes_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path, {"src/main.py": "def main():\n    return 1\n"}
    )

    def generate(_command: list[str], directory: Path, *_rest: object) -> str:
        (directory / "src/new.py").write_text("def helper():\n    return 2\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    proposal = coding.propose_patch("Add a helper", settings, workspace_id, ["src/main.py"])
    _apply(proposal, settings)
    assert (project / "src/new.py").read_text() == "def helper():\n    return 2\n"

    (project / "src/new.py").unlink()
    proposal = coding.propose_patch("Add a helper", settings, workspace_id, ["src/main.py"])
    (project / ".gitignore").write_text("src/new.py\n", encoding="utf-8")
    with pytest.raises(ValueError, match="now ignored"):
        _apply(proposal, settings)
    assert not (project / "src/new.py").exists()


def test_selected_context_budget_rejects_without_truncating_or_invoking_aider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _project, _settings, workspace_id = _repository(
        tmp_path, {"main.py": "def main():\n    return 'a small program'\n"}
    )
    settings = Settings(
        workspace_root=tmp_path / "authorized",
        coding_context_tokens=600,
        coding_max_generation_tokens=64,
    )
    monkeypatch.setattr(coding, "_run_aider", lambda *_args: pytest.fail("Aider must not run"))
    with pytest.raises(ValueError, match="never truncated"):
        coding.propose_patch("Please make this change", settings, workspace_id, ["main.py"])


@pytest.mark.parametrize("change", ["delete", "rename", "binary", "symlink", "mode", "secret"])
def test_unsafe_aider_outputs_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path, {"src/main.py": "def main():\n    return 1\n"}
    )

    def generate(_command: list[str], directory: Path, _home: Path, _settings: Settings) -> str:
        source = directory / "src/main.py"
        if change in {"delete", "rename"}:
            source.unlink()
            if change == "rename":
                (directory / "src/renamed.py").write_text("def main():\n    return 2\n")
        elif change == "binary":
            (directory / "src/image.png").write_bytes(b"\x00\x01")
        elif change == "symlink":
            source.unlink()
            source.symlink_to(project / "src/main.py")
        elif change == "mode":
            source.write_text("def main():\n    return 2\n")
            source.chmod(0o755)
        elif change == "secret":
            source.write_text("API_KEY = 'this-is-a-real-looking-secret-value'\n")
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    with pytest.raises(ValueError):
        coding.propose_patch("Change main", settings, workspace_id, ["src/main.py"])
    assert (project / "src/main.py").read_text() == "def main():\n    return 1\n"


def test_apply_refuses_changed_context_and_workspace_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path, {"main.py": "def main():\n    return 1\n"}
    )

    def generate(_command: list[str], directory: Path, _home: Path, _settings: Settings) -> str:
        (directory / "main.py").write_text("def main():\n    return 2\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    proposal = coding.propose_patch("Change main", settings, workspace_id, ["main.py"])
    (project / "main.py").write_text("changed after proposal\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Context file main.py changed"):
        _apply(proposal, settings)


def test_apply_rejects_context_mode_and_workspace_head_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path, {"main.py": "def main():\n    return 1\n"}
    )

    def generate(_command: list[str], directory: Path, *_rest: object) -> str:
        (directory / "main.py").write_text("def main():\n    return 2\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    proposal = coding.propose_patch("Change main", settings, workspace_id, ["main.py"])
    (project / "main.py").chmod(0o755)
    with pytest.raises(ValueError, match="permissions changed"):
        _apply(proposal, settings)

    (project / "main.py").chmod(0o644)
    (project / "extra.py").write_text("flag = True\n", encoding="utf-8")
    _git(project, "add", "main.py")
    _git(project, "add", "extra.py")
    subprocess.run(
        [
            "git",
            "-C",
            str(project),
            "-c",
            "user.name=AgentFoundry",
            "-c",
            "user.email=agentfoundry@example.invalid",
            "commit",
            "-qm",
            "new head",
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="identity changed"):
        _apply(proposal, settings)


def test_apply_rejects_stored_path_mismatch_and_new_symlink_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path, {"main.py": "def main():\n    return 1\n"}
    )

    def generate(_command: list[str], directory: Path, *_rest: object) -> str:
        (directory / "main.py").write_text("def main():\n    return 2\n", encoding="utf-8")
        (directory / "new.py").write_text("def helper():\n    return 2\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    proposal = coding.propose_patch("Change main", settings, workspace_id, ["main.py"])
    invalid = {**proposal, "affected_files": ["other.py"]}
    with pytest.raises(ValueError, match="patch file list"):
        _apply(cast(coding.PatchProposal, invalid), settings)

    proposal = coding.propose_patch("Change main", settings, workspace_id, ["main.py"])
    outside = tmp_path / "outside.py"
    outside.write_text("user data\n", encoding="utf-8")
    (project / "new.py").symlink_to(outside)
    with pytest.raises(ValueError, match="Symbolic links"):
        _apply(proposal, settings)
    assert outside.read_text() == "user data\n"


def test_apply_detects_affected_hash_changes_after_context_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path, {"main.py": "value = 1\n"}
    )

    def generate(_command: list[str], directory: Path, *_rest: object) -> str:
        (directory / "main.py").write_text("value = 2\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    proposal = coding.propose_patch("Change value", settings, workspace_id, ["main.py"])
    original_reader = coding.read_workspace_file

    def stale_reader(workspace: Workspace, relative: str) -> tuple[str, int]:
        result = original_reader(workspace, relative)
        (project / relative).write_text("changed during apply\n", encoding="utf-8")
        return result

    monkeypatch.setattr(coding, "read_workspace_file", stale_reader)
    with pytest.raises(ValueError, match="changed after proposal"):
        _apply(proposal, settings)
    assert (project / "main.py").read_text() == "changed during apply\n"


def test_apply_rejects_multifile_stale_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path,
        {"a.py": "a = 1\n", "b.py": "b = 2\n"},
    )

    def generate(_command: list[str], directory: Path, _home: Path, _settings: Settings) -> str:
        (directory / "a.py").write_text("a = 10\n", encoding="utf-8")
        (directory / "b.py").write_text("b = 20\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(coding, "_run_aider", generate)
    proposal = coding.propose_patch("Change both values", settings, workspace_id, ["a.py", "b.py"])
    (project / "b.py").write_text("user changed b\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Context file b.py changed"):
        _apply(proposal, settings)
    assert (project / "a.py").read_text() == "a = 1\n"


def test_aider_process_uses_isolated_environment_and_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class Process:
        pid = 123
        returncode = 0

        def communicate(self, *, timeout: float | None = None) -> tuple[str, None]:
            captured["timeout"] = timeout
            return "generated", None

    def fake_popen(*args: object, **kwargs: object) -> Process:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return Process()

    monkeypatch.setattr(
        coding.subprocess, "Popen", fake_popen  # pyright: ignore[reportArgumentType]
    )
    assert (
        coding._run_aider(
            ["aider"], tmp_path, tmp_path, Settings(coding_timeout_seconds=42)
        )
        == "generated"
    )
    assert captured["timeout"] == 42
    kwargs = cast(dict[str, object], captured["kwargs"])
    assert kwargs["start_new_session"] is True
    environment = cast(dict[str, str], kwargs["env"])
    assert "AGENTFOUNDRY_POSTGRES_PASSWORD" not in environment
    assert environment["GIT_CONFIG_VALUE_0"] == "/dev/null"


def test_kills_aider_process_group_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    class Process:
        pid = 123
        returncode = None

        def __init__(self) -> None:
            self.calls = 0

        def communicate(self, *, timeout: float | None = None) -> tuple[str, None]:
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("aider", timeout or 0)
            return "", None

    process = Process()
    signals: list[int] = []

    def fake_popen(*args: object, **kwargs: object) -> Process:
        del args, kwargs
        return process

    def fake_killpg(pid: int, sig: int) -> None:
        del pid
        signals.append(sig)

    monkeypatch.setattr(
        coding.subprocess, "Popen", fake_popen  # pyright: ignore[reportArgumentType]
    )
    monkeypatch.setattr(coding.os, "killpg", fake_killpg)
    with pytest.raises(ValueError, match="deadline"):
        coding._run_aider(["aider"], Path("/tmp"), Path("/tmp"), Settings())
    assert signals == [signal.SIGTERM]


def test_aider_start_failure_and_nonzero_exit_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_to_start(*_args: object, **_kwargs: object) -> None:
        raise OSError("missing Aider")

    monkeypatch.setattr(coding.subprocess, "Popen", fail_to_start)
    with pytest.raises(ValueError, match="Could not start Aider"):
        coding._run_aider(["aider"], tmp_path, tmp_path, Settings())

    class FailedProcess:
        pid = 123
        returncode = 2

        def communicate(self, *, timeout: float | None = None) -> tuple[str, None]:
            del timeout
            return "failed", None

    monkeypatch.setattr(
        coding.subprocess,
        "Popen",
        lambda *_args, **_kwargs: FailedProcess(),
    )
    with pytest.raises(ValueError, match="exit status 2"):
        coding._run_aider(["aider"], tmp_path, tmp_path, Settings())


def test_timeout_escalates_to_kill_when_aider_does_not_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StubbornProcess:
        pid = 123
        returncode = None

        def __init__(self) -> None:
            self.calls = 0

        def communicate(self, *, timeout: float | None = None) -> tuple[str, None]:
            del timeout
            self.calls += 1
            if self.calls < 3:
                raise subprocess.TimeoutExpired("aider", 1)
            return "", None

    process = StubbornProcess()
    signals: list[int] = []
    monkeypatch.setattr(coding.subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(coding.os, "killpg", lambda _pid, sig: signals.append(sig))
    with pytest.raises(ValueError, match="deadline"):
        coding._run_aider(["aider"], Path("/tmp"), Path("/tmp"), Settings())
    assert signals == [signal.SIGTERM, signal.SIGKILL]


@pytest.mark.parametrize(
    ("name", "content", "directory"),
    [
        ("config.py", "x = 1\n", ".env-cache"),
        ("large.py", "x" * (256 * 1024 + 1), None),
        ("invalid.py", "\udcff", None),
        ("secret.py", "API_KEY = 'this-is-a-real-looking-secret-value'\n", None),
        ("image.png", "text", None),
    ],
)
def test_aider_temporary_tree_rejects_sensitive_or_unsupported_outputs(
    tmp_path: Path, name: str, content: str, directory: str | None
) -> None:
    root = tmp_path / "repo"
    target_dir = root / directory if directory else root
    target_dir.mkdir(parents=True)
    (target_dir / name).write_text(content, encoding="utf-8", errors="surrogatepass")
    with pytest.raises(ValueError):
        coding._file_tree(root)


@pytest.mark.parametrize(
    "proposal",
    [
        "",
        "GIT binary patch\n",
        "diff --git a/a.py b/a.py\ndeleted file mode 100644\n",
        "diff --git a/a.py b/a.py\nrename from a.py\n",
        "diff --git a/a.py b/a.py\nold mode 100644\n",
        "diff --git a/a.py b/a.py\nnew mode 100755\n",
        "diff --git a/a.py b/a.py\nnew file mode 120000\n",
    ],
)
def test_patch_parser_rejects_unsafe_patch_headers(tmp_path: Path, proposal: str) -> None:
    with pytest.raises(ValueError):
        coding._patch_paths(tmp_path, proposal)


def test_patch_parser_rejects_escape_sensitive_and_duplicate_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = b"1\t1\t"
    monkeypatch.setattr(coding, "git", lambda *_args: prefix + b"../escape.py\0")
    with pytest.raises(ValueError, match="Invalid workspace-relative"):
        coding._patch_paths(tmp_path, "diff --git a/x.py b/x.py\n")

    monkeypatch.setattr(coding, "git", lambda *_args: prefix + b".env\0")
    with pytest.raises(ValueError, match="disallowed workspace path"):
        coding._patch_paths(tmp_path, "diff --git a/x.py b/x.py\n")

    monkeypatch.setattr(
        coding,
        "git",
        lambda *_args: prefix + b"main.py\0" + prefix + b"main.py\0",
    )
    with pytest.raises(ValueError, match="valid set"):
        coding._patch_paths(tmp_path, "diff --git a/main.py b/main.py\n")


def test_patch_parser_rejects_binary_numstat_and_bad_path_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(coding, "git", lambda *_args: b"-\t-\timage.py\0")
    with pytest.raises(ValueError, match="Binary or malformed"):
        coding._patch_paths(tmp_path, "diff --git a/image.py b/image.py\n")
    monkeypatch.setattr(coding, "git", lambda *_args: b"1\t1\t\xff.py\0")
    with pytest.raises(ValueError, match="invalid file path"):
        coding._patch_paths(tmp_path, "diff --git a/main.py b/main.py\n")


def test_context_selection_allows_empty_but_rejects_duplicate_excess_and_secret_files(
    tmp_path: Path,
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path,
        {
            "main.py": "print('safe')\n",
            "config.py": "API_KEY = 'this-is-a-real-looking-secret-value'\n",
        },
    )
    workspace = list_workspaces(settings)[0]
    assert coding._selected_context(workspace, "Change code", [], settings) == ({}, {}, {})
    with pytest.raises(ValueError, match="more than once"):
        coding._selected_context(workspace, "Change code", ["main.py", "main.py"], settings)
    with pytest.raises(ValueError, match="at most"):
        coding._selected_context(workspace, "Change code", [f"f{i}.py" for i in range(9)], settings)
    with pytest.raises(ValueError, match="credential-like"):
        coding.propose_patch("Change code", settings, workspace_id, ["config.py"])
    assert (project / "main.py").exists()


def test_context_selection_rejects_non_git_and_unexpected_file_types(tmp_path: Path) -> None:
    root = tmp_path / "authorized"
    project = root / "plain"
    project.mkdir(parents=True)
    (project / "main.py").write_text("print('safe')\n", encoding="utf-8")
    (project / "notes.csv").write_text("a,b\n", encoding="utf-8")
    settings = Settings(workspace_root=root)
    workspace_id = list_workspaces(settings)[0].id
    with pytest.raises(ValueError, match="Git repository"):
        coding.propose_patch("Change code", settings, workspace_id, ["main.py"])

    project = root / "git-project"
    project.mkdir()
    (project / "main.py").write_text("print('safe')\n", encoding="utf-8")
    _git(project, "init", "-q", "-b", "main")
    _git(project, "add", "-A")
    subprocess.run(
        [
            "git",
            "-C",
            str(project),
            "-c",
            "user.name=AgentFoundry",
            "-c",
            "user.email=agentfoundry@example.invalid",
            "commit",
            "-qm",
            "baseline",
        ],
        check=True,
    )
    git_workspace = next(item for item in list_workspaces(settings) if item.name == "git-project")
    with pytest.raises(ValueError, match="file type"):
        coding._selected_context(git_workspace, "Change", ["notes.csv"], settings)


def test_proposal_rejects_stale_context_noop_whitespace_and_ignored_additions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, settings, workspace_id = _repository(
        tmp_path,
        {
            "main.py": "value = 1\n",
            ".gitignore": "ignored.py\n",
        },
    )
    context = coding.inspect_coding_context("Change", settings, workspace_id, ["main.py"])

    def stale(*_args: object, **_kwargs: object) -> str:
        return ""

    (project / "main.py").write_text("value = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed before execution approval"):
        coding.propose_patch(
            "Change", settings, workspace_id, ["main.py"], expected_context=context
        )
    (project / "main.py").write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(coding, "_run_aider", stale)
    with pytest.raises(ValueError, match="did not propose"):
        coding.propose_patch("Change", settings, workspace_id, ["main.py"])

    monkeypatch.setattr(
        coding,
        "_run_aider",
        lambda _command, directory, *_rest: (
            (directory / "main.py").write_text("value = 2  \n", encoding="utf-8")
            and ""
        ),
    )
    with pytest.raises(ValueError, match="whitespace errors"):
        coding.propose_patch("Change", settings, workspace_id, ["main.py"])

    def ignored(_command: list[str], directory: Path, *_rest: object) -> str:
        (directory / "ignored.py").write_text("value = 2\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(coding, "_run_aider", ignored)
    with pytest.raises(ValueError, match="ignored by the target"):
        coding.propose_patch("Add a file", settings, workspace_id, ["main.py"])


def test_proposal_rejects_outside_temporary_files_and_git_init_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _project, settings, workspace_id = _repository(
        tmp_path, {"main.py": "value = 1\n"}
    )

    def outside(_command: list[str], directory: Path, *_rest: object) -> str:
        (directory.parent / "unexpected").write_text("should not persist", encoding="utf-8")
        (directory / "main.py").write_text("value = 2\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(coding, "_run_aider", outside)
    with pytest.raises(ValueError, match="outside its temporary repository"):
        coding.propose_patch("Change", settings, workspace_id, ["main.py"])

    original_run = coding.subprocess.run

    def fail_git_init(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if command[1:3] == ["init", "--quiet"]:
            raise OSError("git init failed")
        return original_run(command, **kwargs)

    monkeypatch.setattr(coding.subprocess, "run", fail_git_init)
    with pytest.raises(ValueError, match="prepare an isolated Git workspace"):
        coding.propose_patch("Change", settings, workspace_id, ["main.py"])
