"""Access only workspaces explicitly mounted for AgentFoundry."""

import hashlib
import subprocess  # nosec B404 -- Only fixed-argv Git calls with shell disabled.
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import gettempdir

from agentfoundry.settings import Settings

DEMO_WORKSPACE = Path("/workspace/demo")
EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".next",
        ".nuxt",
        ".cache",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "build",
        "dist",
        "target",
        "coverage",
        "htmlcov",
        ".aws",
        ".ssh",
        ".gnupg",
        ".azure",
        ".config",
        ".idea",
        ".vscode",
        ".terraform",
        ".gradle",
        ".turbo",
        ".parcel-cache",
        "secrets",
        "credentials",
        "private",
    }
)
TEXT_SUFFIXES = frozenset(
    {
        ".c",
        ".cc",
        ".cpp",
        ".cs",
        ".css",
        ".dart",
        ".ex",
        ".exs",
        ".go",
        ".h",
        ".hpp",
        ".html",
        ".java",
        ".js",
        ".jsx",
        ".json",
        ".kt",
        ".md",
        ".php",
        ".py",
        ".rb",
        ".rs",
        ".scss",
        ".sh",
        ".sql",
        ".swift",
        ".toml",
        ".ts",
        ".tsx",
        ".txt",
        ".vue",
        ".xml",
        ".yaml",
        ".yml",
    }
)
TEXT_NAMES = frozenset(
    {
        "dockerfile",
        "makefile",
        "justfile",
        "license",
        "procfile",
        "readme",
        "cargofile",
        "gemfile",
    }
)
MAX_SOURCE_BYTES = 256 * 1024


@dataclass(frozen=True)
class Workspace:
    id: str
    name: str
    path: Path
    is_git: bool
    is_demo: bool = False


def git_environment(home: Path | None = None) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home or Path(gettempdir())),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_CONFIG_COUNT": "3",
        "GIT_CONFIG_KEY_0": "core.hooksPath",
        "GIT_CONFIG_VALUE_0": "/dev/null",
        "GIT_CONFIG_KEY_1": "core.fsmonitor",
        "GIT_CONFIG_VALUE_1": "false",
        "GIT_CONFIG_KEY_2": "core.attributesFile",
        "GIT_CONFIG_VALUE_2": "/dev/null",
    }


def git(workspace: Path, *args: str, timeout: int = 10) -> bytes:
    try:
        result = subprocess.run(  # nosec B603
            # Fixed Git argv; shell disabled, bounded timeout, hooks disabled.
            ["/usr/bin/git", "-C", str(workspace), *args],
            check=True,
            capture_output=True,
            timeout=timeout,
            env=git_environment(),
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"Git operation failed ({type(error).__name__}).") from None
    return result.stdout


def _is_git_root(path: Path) -> bool:
    try:
        root = git(path, "rev-parse", "--show-toplevel").decode("utf-8").strip()
        git_dir = git(path, "rev-parse", "--absolute-git-dir").decode("utf-8").strip()
    except (ValueError, UnicodeDecodeError):
        return False
    resolved = path.resolve()
    return Path(root).resolve() == resolved and Path(git_dir).resolve().is_relative_to(resolved)


def _workspace_id(name: str) -> str:
    return "ws-" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]


def _is_safe_workspace(path: Path, root: Path) -> bool:
    if path.is_symlink() or not path.is_dir():
        return False
    try:
        resolved_root = root.resolve(strict=True)
        resolved_path = path.resolve(strict=True)
    except OSError:
        return False
    return resolved_path.parent == resolved_root


def list_workspaces(settings: Settings) -> list[Workspace]:
    workspaces: list[Workspace] = []
    if _is_git_root(DEMO_WORKSPACE):
        workspaces.append(
            Workspace("demo", "Pricing Demo", DEMO_WORKSPACE, True, is_demo=True)
        )

    root = settings.workspace_root
    try:
        children = sorted(root.iterdir(), key=lambda path: path.name.casefold())
    except OSError:
        children = []
    for path in children:
        if (
            path.name.startswith(".")
            or path.name.casefold() in EXCLUDED_DIRS
            or not _is_safe_workspace(path, root)
        ):
            continue
        workspaces.append(
            Workspace(_workspace_id(path.name), path.name, path, _is_git_root(path))
        )
    return workspaces


def resolve_workspace(workspace_id: str, settings: Settings) -> Workspace:
    for workspace in list_workspaces(settings):
        if workspace.id == workspace_id:
            return workspace
    raise ValueError("The selected workspace is not available.")


def workspace_identity(workspace: Workspace) -> str:
    """Fingerprint the selected Git repository without storing a host path."""
    if not workspace.is_git:
        raise ValueError("Coding changes require a Git repository.")
    try:
        git_dir = git(workspace.path, "rev-parse", "--absolute-git-dir").decode().strip()
        head = git(workspace.path, "rev-parse", "--verify", "HEAD").decode().strip()
    except (ValueError, UnicodeDecodeError):
        raise ValueError("Coding requires a Git repository with an initial commit.") from None
    identity = "\0".join((workspace.id, str(workspace.path.resolve()), git_dir, head))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def safe_relative_path(value: str, *, allow_root: bool = False) -> str:
    if allow_root and value == "":
        return ""
    if not value or value.startswith("/") or "\\" in value or "\0" in value:
        raise ValueError("Invalid workspace-relative path.")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Invalid workspace-relative path.")
    if any(not part.isprintable() for part in parts):
        raise ValueError("Invalid workspace-relative path.")
    return PurePosixPath(*parts).as_posix()


def is_sensitive_path(relative: str) -> bool:
    parts = PurePosixPath(relative).parts
    if any(part.casefold() in EXCLUDED_DIRS for part in parts):
        return True
    name = parts[-1].casefold() if parts else ""
    return (
        name.startswith(".env")
        or name.startswith(".aider")
        or name in {".npmrc", ".pypirc", "credentials", "secrets"}
        or name in {".gitignore", ".gitattributes", ".gitmodules", ".gitconfig"}
        or "credential" in name
        or "secret" in name
        or "private_key" in name
        or name in {"id_rsa", "id_ed25519", "id_ecdsa"}
        or Path(name).suffix in {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"}
    )


def is_text_source(relative: str) -> bool:
    name = PurePosixPath(relative).name.casefold()
    return Path(name).suffix in TEXT_SUFFIXES or name in TEXT_NAMES


def _checked_path(
    workspace: Workspace, relative: str, *, allow_missing: bool = False
) -> Path:
    relative = safe_relative_path(relative)
    if is_sensitive_path(relative):
        raise ValueError("Sensitive workspace files are not accessible.")
    root = workspace.path.resolve(strict=True)
    current = workspace.path
    parts = PurePosixPath(relative).parts
    for index, part in enumerate(parts):
        current = current / part
        if current.is_symlink():
            raise ValueError("Symbolic links are not accessible.")
        if not current.exists():
            if allow_missing:
                continue
            raise ValueError("Workspace path does not exist.")
        if index < len(parts) - 1 and not current.is_dir():
            raise ValueError("Workspace path is not a directory.")
    try:
        resolved = current.resolve(strict=not allow_missing)
        if not resolved.is_relative_to(root):
            raise ValueError("Workspace path is outside the authorized project.")
    except OSError:
        raise ValueError("Workspace path does not exist.") from None
    return current


def workspace_target_path(
    workspace: Workspace, relative: str, *, allow_missing: bool = False
) -> Path:
    """Resolve a validated relative path without following symlinks."""
    return _checked_path(workspace, relative, allow_missing=allow_missing)


def read_workspace_file(workspace: Workspace, relative: str) -> tuple[str, int]:
    relative = safe_relative_path(relative)
    if is_sensitive_path(relative):
        raise ValueError("Sensitive workspace files are not accessible.")
    if not is_text_source(relative):
        raise ValueError("This file type is not available in the source viewer.")
    if workspace.is_git and relative not in _git_files(workspace):
        raise ValueError("Ignored or unavailable workspace files are not accessible.")
    path = _checked_path(workspace, relative)
    if not path.is_file() or path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError("The selected source file is unavailable or too large.")
    try:
        with path.open("rb") as source:
            data = source.read(MAX_SOURCE_BYTES + 1)
        if len(data) > MAX_SOURCE_BYTES:
            raise ValueError("The selected source file is unavailable or too large.")
        text = data.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        raise ValueError("The selected file is not readable UTF-8 text.") from None
    return text, len(data)


def _git_files(workspace: Workspace) -> set[str]:
    try:
        output = git(
            workspace.path,
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        )
        paths = output.decode("utf-8").split("\0")
    except (ValueError, UnicodeDecodeError):
        return set()
    return {
        path
        for path in paths
        if path
        and not is_sensitive_path(path)
        and all(part not in EXCLUDED_DIRS for part in PurePosixPath(path).parts[:-1])
        and not Path(path).is_absolute()
    }


def _git_status(workspace: Workspace) -> dict[str, str]:
    try:
        output = git(
            workspace.path,
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
            "--no-renames",
        )
    except ValueError:
        return {}
    result: dict[str, str] = {}
    for record in output.split(b"\0"):
        if len(record) < 4 or record[2:3] != b" ":
            continue
        try:
            status, path = record[:2].decode("ascii"), record[3:].decode("utf-8")
        except UnicodeDecodeError:
            continue
        if not is_sensitive_path(path):
            result[path] = status.strip() or "?"
    return result


def workspace_status(workspace: Workspace) -> dict[str, object]:
    if not workspace.is_git:
        return {"is_git": False, "branch": None, "changed_files": []}
    try:
        branch = git(workspace.path, "branch", "--show-current").decode().strip() or None
    except (ValueError, UnicodeDecodeError):
        branch = None
    changes = _git_status(workspace)
    result: dict[str, object] = {
        "is_git": True,
        "branch": branch,
        "changed_files": [
            {"path": path, "status": status}
            for path, status in sorted(changes.items())
            if not is_sensitive_path(path)
        ],
    }
    return result


def workspace_tree(workspace: Workspace, relative: str = "") -> list[dict[str, object]]:
    relative = safe_relative_path(relative, allow_root=True)
    if relative and is_sensitive_path(relative):
        raise ValueError("Sensitive workspace paths are not accessible.")
    directory = workspace.path if not relative else _checked_path(workspace, relative)
    if not directory.is_dir():
        raise ValueError("The selected workspace path is not a directory.")
    root = workspace.path.resolve(strict=True)
    resolved = directory.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError("Workspace path is outside the authorized project.")

    git_files = _git_files(workspace) if workspace.is_git else None
    prefix = f"{relative}/" if relative else ""
    children: dict[str, bool] = {}
    if git_files is not None:
        for file in git_files:
            if not file.startswith(prefix):
                continue
            rest = file[len(prefix) :]
            if not rest:
                continue
            name, separator, _tail = rest.partition("/")
            children[name] = bool(separator)
    else:
        try:
            for entry in directory.iterdir():
                if entry.is_symlink() or (
                    entry.name.startswith(".") and entry.name in EXCLUDED_DIRS
                ):
                    continue
                child_relative = f"{prefix}{entry.name}"
                if is_sensitive_path(child_relative):
                    continue
                if entry.is_dir():
                    children[entry.name] = True
                elif entry.is_file():
                    children[entry.name] = False
        except OSError:
            raise ValueError("The workspace directory could not be read.") from None

    status = _git_status(workspace) if workspace.is_git else {}
    result: list[dict[str, object]] = []
    for name, is_directory in sorted(
        children.items(), key=lambda item: (not item[1], item[0].casefold())
    ):
        child_relative = f"{prefix}{name}"
        child = directory / name
        if child.is_symlink() or is_sensitive_path(child_relative):
            continue
        size = child.stat().st_size if child.is_file() else None
        result.append(
            {
                "name": name,
                "path": child_relative,
                "type": "directory" if is_directory else "file",
                "size_bytes": size,
                "selectable": bool(
                    not is_directory
                    and is_text_source(child_relative)
                    and size is not None
                    and size <= MAX_SOURCE_BYTES
                ),
                "git_status": status.get(child_relative),
            }
        )
    return result


def git_ignores_path(workspace: Workspace, relative: str) -> bool:
    relative = safe_relative_path(relative)
    try:
        result = subprocess.run(  # nosec B603
            # Fixed Git ignore-check argv; shell disabled with bounded timeout.
            [
                "/usr/bin/git",
                "-C",
                str(workspace.path),
                "check-ignore",
                "--no-index",
                "-q",
                "--",
                relative,
            ],
            capture_output=True,
            timeout=10,
            env=git_environment(),
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"Git ignore check failed ({type(error).__name__}).") from None
    if result.returncode not in (0, 1):
        raise ValueError("Git could not check the workspace ignore rules.")
    return result.returncode == 0
