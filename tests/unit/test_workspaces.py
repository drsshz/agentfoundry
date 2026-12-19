import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from agentfoundry.settings import Settings
from agentfoundry.workspaces import (
    git,
    git_ignores_path,
    list_workspaces,
    read_workspace_file,
    resolve_workspace,
    safe_relative_path,
    workspace_status,
    workspace_tree,
)


def _repository(path: Path, files: dict[str, str]) -> None:
    path.mkdir(parents=True)
    for relative, content in files.items():
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "init", "-q", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=AgentFoundry",
            "-c",
            "user.email=agentfoundry@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )


def test_workspace_list_is_limited_to_direct_non_symlink_projects(tmp_path: Path) -> None:
    root = tmp_path / "authorized"
    root.mkdir()
    _repository(root / "alpha", {"main.py": "print('a')\n"})
    (root / "plain").mkdir()
    (root / "plain" / "nested").mkdir()
    _repository(root / ".hidden", {"main.py": "print('hidden')\n"})
    (root / "alias").symlink_to(root / "alpha", target_is_directory=True)

    workspaces = list_workspaces(Settings(workspace_root=root))

    assert {workspace.name for workspace in workspaces} == {"alpha", "plain"}
    alpha = next(workspace for workspace in workspaces if workspace.name == "alpha")
    assert alpha.is_git
    assert not next(workspace for workspace in workspaces if workspace.name == "plain").is_git
    assert resolve_workspace(alpha.id, Settings(workspace_root=root)) == alpha
    with pytest.raises(ValueError, match="not available"):
        resolve_workspace("../../etc", Settings(workspace_root=root))


def test_lazy_tree_respects_gitignore_and_reports_git_changes(tmp_path: Path) -> None:
    root = tmp_path / "authorized"
    project = root / "fixture"
    _repository(
        project,
        {
            ".gitignore": "ignored.py\n",
            ".env": "SHOULD_NOT_APPEAR=secret\n",
            "README.md": "Fixture\n",
            "src/main.py": "print('before')\n",
            "src/ignored.py": "print('ignored')\n",
        },
    )
    (project / "src/main.py").write_text("print('changed')\n", encoding="utf-8")
    (project / "src/new.py").write_text("print('new')\n", encoding="utf-8")
    workspace = list_workspaces(Settings(workspace_root=root))[0]

    root_entries = workspace_tree(workspace)
    assert [entry["name"] for entry in root_entries] == ["src", "README.md"]
    source_entries = workspace_tree(workspace, "src")
    assert [entry["name"] for entry in source_entries] == ["main.py", "new.py"]
    main = next(entry for entry in source_entries if entry["name"] == "main.py")
    new = next(entry for entry in source_entries if entry["name"] == "new.py")
    assert main["git_status"] == "M"
    assert new["git_status"] == "??"
    assert all(entry["name"] != ".env" for entry in root_entries)
    assert workspace_status(workspace)["branch"] == "main"


def test_source_access_rejects_traversal_symlinks_and_sensitive_files(tmp_path: Path) -> None:
    root = tmp_path / "authorized"
    project = root / "fixture"
    _repository(project, {"src/main.py": "print('safe')\n", ".env": "SECRET=x\n"})
    outside = tmp_path / "outside.py"
    outside.write_text("print('outside')\n", encoding="utf-8")
    (project / "escape.py").symlink_to(outside)
    workspace = list_workspaces(Settings(workspace_root=root))[0]

    assert read_workspace_file(workspace, "src/main.py")[0] == "print('safe')\n"
    for path in ("../outside.py", ".env", "escape.py", ".git/config"):
        with pytest.raises(ValueError):
            read_workspace_file(workspace, path)
    with pytest.raises(ValueError):
        workspace_tree(workspace, "../")


def test_safe_paths_types_and_sensitive_names() -> None:
    assert safe_relative_path("src/main.py") == "src/main.py"
    assert safe_relative_path("", allow_root=True) == ""
    for path in ("", "../outside.py", "/etc/passwd", "src//main.py", "a\\b.py", "a\x00b.py"):
        with pytest.raises(ValueError):
            safe_relative_path(path)
    assert safe_relative_path("src/hidden.py")


def test_workspace_discovery_and_plain_directory_tree(tmp_path: Path) -> None:
    missing = tmp_path / "not-created"
    assert list_workspaces(Settings(workspace_root=missing)) == []

    root = tmp_path / "authorized"
    project = root / "plain"
    (project / "src").mkdir(parents=True)
    (project / "src/main.py").write_text("print('safe')\n", encoding="utf-8")
    (project / ".env.local").write_text("SECRET=x\n", encoding="utf-8")
    (project / "image.png").write_bytes(b"not text")
    (project / "link.py").symlink_to(project / "src/main.py")
    workspace = list_workspaces(Settings(workspace_root=root))[0]
    entries = workspace_tree(workspace)
    assert [entry["name"] for entry in entries] == ["src", "image.png"]
    assert entries[1]["selectable"] is False
    assert workspace_status(workspace) == {
        "is_git": False,
        "branch": None,
        "changed_files": [],
    }
    with pytest.raises(ValueError, match="Git repository"):
        from agentfoundry.workspaces import workspace_identity

        workspace_identity(workspace)


def test_file_access_rejects_nontext_oversized_and_invalid_utf8(tmp_path: Path) -> None:
    root = tmp_path / "authorized"
    project = root / "plain"
    project.mkdir(parents=True)
    (project / "large.py").write_bytes(b"a" * (256 * 1024 + 1))
    (project / "invalid.py").write_bytes(b"\xff")
    workspace = list_workspaces(Settings(workspace_root=root))[0]
    for path in ("large.py", "invalid.py", "missing.py", "photo.png"):
        with pytest.raises(ValueError):
            read_workspace_file(workspace, path)


def test_git_errors_and_ignore_check_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        patch("agentfoundry.workspaces.subprocess.run", side_effect=OSError),
        pytest.raises(ValueError, match="Git operation failed"),
    ):
        git(tmp_path, "status")

    root = tmp_path / "fixtures"
    project = root / "fixture"
    _repository(project, {"main.py": "print('ok')\n"})
    settings = Settings(workspace_root=root)
    workspace = list_workspaces(settings)[0]
    assert not git_ignores_path(workspace, "new.py")
    ignored = subprocess.CompletedProcess(args=[], returncode=0, stdout=b"", stderr=b"")
    monkeypatch.setattr("agentfoundry.workspaces.subprocess.run", lambda *_args, **_kwargs: ignored)
    assert git_ignores_path(workspace, "new.py")
    failed = subprocess.CompletedProcess(args=[], returncode=2, stdout=b"", stderr=b"")
    monkeypatch.setattr("agentfoundry.workspaces.subprocess.run", lambda *_args, **_kwargs: failed)
    with pytest.raises(ValueError, match="could not check"):
        git_ignores_path(workspace, "new.py")
    assert project.exists()


def test_git_status_filters_bad_and_sensitive_records(tmp_path: Path) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    from agentfoundry.workspaces import Workspace, _git_status

    workspace = Workspace("x", "repo", project, True)
    output = (
        b" M main.py\0bad\0 M .env\0"
        b" M \xff.py\0?? new.py\0"
    )
    with patch("agentfoundry.workspaces.git", return_value=output):
        assert _git_status(workspace) == {"main.py": "M", "new.py": "??"}
