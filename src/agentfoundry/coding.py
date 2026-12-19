"""Generate and apply bounded Aider patches in authorized Git workspaces."""

import hashlib
import json
import os
import re
import signal
import stat
import subprocess  # nosec B404 -- Only direct fixed-argv Git/Aider calls with shell disabled.
import tempfile
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path, PurePosixPath
from time import perf_counter
from typing import TypedDict

from loguru import logger

from agentfoundry.settings import Settings
from agentfoundry.workspaces import (
    Workspace,
    git,
    git_environment,
    git_ignores_path,
    is_sensitive_path,
    is_text_source,
    read_workspace_file,
    resolve_workspace,
    safe_relative_path,
    workspace_identity,
    workspace_target_path,
)

AIDER = "/opt/aider/.venv/bin/aider"
MAX_CONTEXT_FILES = 8
PROMPT_RESERVE_TOKENS = 512
SECRET_MARKERS = (
    "-----BEGIN PRIVATE KEY-----",
    "-----BEGIN RSA PRIVATE KEY-----",
    "-----BEGIN EC PRIVATE KEY-----",
    "-----BEGIN OPENSSH PRIVATE KEY-----",
)
SECRET_ASSIGNMENT = re.compile(
    r"(?im)^\s*(?:AWS_SECRET_ACCESS_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|"
    r"(?:[A-Z0-9]+_)?(?:TOKEN|API_KEY|SECRET_KEY|ACCESS_TOKEN))\s*[:=]\s*"
    r"(['\"]?)([^'\"\s#]{16,})\1\s*(?:#.*)?$"
)


class PatchProposal(TypedDict):
    workspace_id: str
    workspace_name: str
    workspace_identity: str
    context_files: list[str]
    context_hashes: dict[str, str]
    context_modes: dict[str, int]
    patch: str
    affected_files: list[str]
    base_hashes: dict[str, str | None]
    base_modes: dict[str, int | None]


class CodingContext(TypedDict):
    workspace_id: str
    workspace_name: str
    workspace_identity: str
    context_files: list[str]
    context_hashes: dict[str, str]
    context_modes: dict[str, int]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _has_secret_material(data: bytes) -> bool:
    text = data.decode("utf-8")
    return any(marker in text for marker in SECRET_MARKERS) or bool(
        SECRET_ASSIGNMENT.search(text)
    )


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _aider_command(
    directory: Path,
    home: Path,
    settings_path: Path,
    request: str,
    settings: Settings,
    context_files: Sequence[str],
) -> list[str]:
    model_settings = [
        {
            "name": f"ollama_chat/{settings.ollama_code_model}",
            "extra_params": {
                "num_ctx": settings.coding_context_tokens,
                "num_predict": settings.coding_max_generation_tokens,
                "num_thread": settings.ollama_num_threads,
            },
        }
    ]
    settings_path.write_text(json.dumps(model_settings), encoding="utf-8")
    return [
        AIDER,
        "--model",
        f"ollama_chat/{settings.ollama_code_model}",
        "--model-settings-file",
        str(settings_path),
        "--edit-format",
        "whole",
        "--input-history-file",
        str(home / "input.history"),
        "--chat-history-file",
        str(home / "chat.history"),
        "--llm-history-file",
        str(home / "llm.history"),
        "--yes-always",
        "--no-auto-commits",
        "--no-auto-lint",
        "--no-auto-test",
        "--no-suggest-shell-commands",
        "--no-gitignore",
        "--analytics-disable",
        "--no-check-update",
        "--map-tokens",
        "0",
        "--message",
        request,
        *context_files,
    ]


def _run_aider(command: list[str], directory: Path, home: Path, settings: Settings) -> str:
    environment = git_environment(home)
    environment.update(
        {
            "PATH": "/opt/aider/.venv/bin:/usr/bin:/bin",
            "OLLAMA_API_BASE": settings.ollama_api_base_url,
            "PYTHONNOUSERSITE": "1",
            "PYTHONUNBUFFERED": "1",
            "NO_COLOR": "1",
            "TERM": "dumb",
            "AIDER_ANALYTICS": "false",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "TMPDIR": str(home),
        }
    )
    try:
        process = subprocess.Popen(  # nosec B603
            # Fixed Aider path and argv; shell disabled, with enforced deadline.
            command,
            cwd=directory,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except OSError as error:
        raise ValueError(f"Could not start Aider ({type(error).__name__}).") from None
    try:
        output, _ = process.communicate(timeout=settings.coding_timeout_seconds)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
        raise ValueError(
            f"Aider exceeded its {settings.coding_timeout_seconds}s deadline and was stopped."
        ) from None
    if process.returncode:
        logger.error("Aider exited with status {}", process.returncode)
        raise ValueError(f"Aider failed with exit status {process.returncode}.")
    return output or ""


def _file_tree(root: Path) -> dict[str, tuple[bytes, int]]:
    result: dict[str, tuple[bytes, int]] = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if relative == ".git" or relative.startswith(".git/"):
            continue
        if path.is_symlink():
            raise ValueError("Aider produced a symbolic link; the proposal was discarded.")
        if path.is_dir():
            if is_sensitive_path(relative):
                raise ValueError("Aider created a sensitive workspace path.")
            continue
        if not path.is_file():
            raise ValueError("Aider produced an unsupported filesystem entry.")
        safe_relative_path(relative)
        if is_sensitive_path(relative) or not is_text_source(relative):
            raise ValueError("Aider created or changed a disallowed file type.")
        if path.stat().st_size > 256 * 1024:
            raise ValueError("Aider produced a file larger than the workspace limit.")
        data = path.read_bytes()
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("Aider produced a binary file; the proposal was discarded.") from None
        if _has_secret_material(data):
            raise ValueError("Aider's temporary workspace contains credential-like content.")
        result[relative] = (data, _mode(path))
    return result


def _patch_paths(root: Path, patch: str) -> list[str]:
    if (
        not patch
        or "GIT binary patch" in patch
        or "Binary files " in patch
        or "deleted file mode " in patch
        or "rename from " in patch
        or "rename to " in patch
        or re.search(r"(?m)^old mode ", patch)
        or re.search(r"(?m)^new mode (?!100644$)", patch)
    ):
        raise ValueError("The proposal contains a deletion, rename, binary file, or mode change.")
    for line in patch.splitlines():
        if line.startswith("new file mode ") and line != "new file mode 100644":
            raise ValueError("Executable files and symbolic links are not allowed in proposals.")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as file:
        file.write(patch)
        file.flush()
        output = git(root, "apply", "--numstat", "-z", file.name)
    paths: list[str] = []
    for record in output.split(b"\0"):
        if not record:
            continue
        fields = record.split(b"\t", 2)
        if len(fields) != 3 or fields[0] == b"-" or fields[1] == b"-":
            raise ValueError("Binary or malformed patches are not allowed.")
        try:
            relative = fields[2].decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("The patch contains an invalid file path.") from None
        safe_relative_path(relative)
        if is_sensitive_path(relative) or not is_text_source(relative):
            raise ValueError("The patch touches a disallowed workspace path.")
        paths.append(relative)
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("The patch does not contain a valid set of source files.")
    return paths


def _selected_context(
    workspace: Workspace,
    request: str,
    context_files: Sequence[str],
    settings: Settings,
) -> tuple[dict[str, bytes], dict[str, str], dict[str, int]]:
    if not workspace.is_git:
        raise ValueError("Coding requests require a Git repository.")
    if len(context_files) > MAX_CONTEXT_FILES:
        raise ValueError(f"Select at most {MAX_CONTEXT_FILES} context files.")
    normalized = [safe_relative_path(path) for path in context_files]
    if len(normalized) != len(set(normalized)):
        raise ValueError("A context file was selected more than once.")

    contents: dict[str, bytes] = {}
    hashes: dict[str, str] = {}
    modes: dict[str, int] = {}
    total_bytes = len(request.encode("utf-8"))
    for relative in normalized:
        text, size = read_workspace_file(workspace, relative)
        data = text.encode("utf-8")
        source = workspace.path.joinpath(*PurePosixPath(relative).parts)
        if _has_secret_material(data):
            raise ValueError(
                f"{relative} contains credential-like content and cannot be sent to Aider."
            )
        contents[relative] = data
        hashes[relative] = _sha256(data)
        modes[relative] = _mode(source)
        total_bytes += size

    budget = (
        settings.coding_context_tokens
        - settings.coding_max_generation_tokens
        - PROMPT_RESERVE_TOKENS
    )
    if budget <= 0 or total_bytes > budget:
        raise ValueError(
            f"Selected files and request use about {total_bytes} bytes, above the "
            f"{max(budget, 0)}-byte coding context allowance. Select fewer or smaller files; "
            "source files are never truncated."
        )
    return contents, hashes, modes


def inspect_coding_context(
    request: str,
    settings: Settings,
    workspace_id: str,
    context_files: Sequence[str],
) -> CodingContext:
    workspace = resolve_workspace(workspace_id, settings)
    _contents, hashes, modes = _selected_context(
        workspace, request, context_files, settings
    )
    return CodingContext(
        workspace_id=workspace.id,
        workspace_name=workspace.name,
        workspace_identity=workspace_identity(workspace),
        context_files=list(context_files),
        context_hashes=hashes,
        context_modes=modes,
    )


def propose_patch(
    request: str,
    settings: Settings,
    workspace_id: str = "demo",
    context_files: Sequence[str] = ("pricing.py",),
    *,
    expected_context: CodingContext | None = None,
) -> PatchProposal:
    workspace = resolve_workspace(workspace_id, settings)
    contents, context_hashes, context_modes = _selected_context(
        workspace, request, context_files, settings
    )
    identity = workspace_identity(workspace)
    if expected_context is not None and (
        expected_context["workspace_id"] != workspace.id
        or expected_context["workspace_name"] != workspace.name
        or expected_context["workspace_identity"] != identity
        or expected_context["context_hashes"] != context_hashes
        or expected_context["context_modes"] != context_modes
    ):
        raise ValueError(
            "The selected workspace or context files changed before execution approval."
        )
    start = perf_counter()
    with tempfile.TemporaryDirectory(prefix="agentfoundry-aider-") as temporary:
        root = Path(temporary)
        repository, home, template = root / "repo", root / "home", root / "empty-template"
        repository.mkdir()
        home.mkdir()
        template.mkdir()
        settings_path = root / "model-settings.json"
        for relative, data in contents.items():
            target = repository.joinpath(*PurePosixPath(relative).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            os.chmod(target, context_modes[relative])
        environment = git_environment(home)
        environment["GIT_TEMPLATE_DIR"] = str(template)
        try:
            subprocess.run(  # nosec B603
                # Fixed Git command and argv, shell disabled.
                ["/usr/bin/git", "init", "--quiet", "-b", "main", str(repository)],
                check=True,
                capture_output=True,
                timeout=10,
                env=environment,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(
                f"Could not prepare an isolated Git workspace ({type(error).__name__})."
            ) from None
        if contents:
            git(repository, "add", "-f", "--", *contents)
        baseline = git(repository, "write-tree").decode("ascii").strip()
        command = _aider_command(
            repository,
            home,
            settings_path,
            request,
            settings,
            list(contents),
        )
        output = _run_aider(command, repository, home, settings)
        if {path.name for path in root.iterdir()} != {
            "repo",
            "home",
            "empty-template",
            "model-settings.json",
        }:
            raise ValueError("Aider accessed an unexpected path outside its temporary repository.")

        proposed_files = _file_tree(repository)
        # New files have no user-owned mode to preserve. Normalize Aider's
        # umask-dependent mode in the disposable repository to a safe 0644.
        for path in proposed_files.keys() - contents.keys():
            target = repository.joinpath(*PurePosixPath(path).parts)
            target.chmod(0o644)
        if proposed_files.keys() - contents.keys():
            proposed_files = _file_tree(repository)
        if any(path not in proposed_files for path in contents):
            raise ValueError("Aider deleted a selected source file; deletions are not allowed.")
        affected = sorted(
            path
            for path, (data, mode) in proposed_files.items()
            if path not in contents
            or data != contents[path]
            or mode != context_modes[path]
        )
        if not affected:
            raise ValueError("Aider did not propose any file changes.")
        for path in affected:
            if path in contents and proposed_files[path][1] != context_modes[path]:
                raise ValueError("Executable permission changes are not allowed.")
            if path not in contents and proposed_files[path][1] != 0o644:
                raise ValueError("New files must use non-executable permissions.")
        new_files = [path for path in affected if path not in contents]
        if new_files:
            git(repository, "add", "--intent-to-add", "-f", "--", *new_files)
        patch = git(
            repository,
            "diff",
            "--binary",
            "--no-ext-diff",
            "--no-color",
            "--no-renames",
            baseline,
            "--",
        ).decode("utf-8")
        patch_files = _patch_paths(repository, patch)
        if sorted(patch_files) != affected:
            raise ValueError("The generated patch does not match the validated file set.")
        try:
            git(repository, "diff", "--check", baseline)
        except ValueError:
            raise ValueError("Aider produced a patch with whitespace errors.") from None

        base_hashes: dict[str, str | None] = {}
        base_modes: dict[str, int | None] = {}
        for relative in affected:
            if relative in contents:
                base_hashes[relative] = context_hashes[relative]
                base_modes[relative] = context_modes[relative]
                continue
            target = workspace_target_path(workspace, relative, allow_missing=True)
            if target.is_symlink():
                raise ValueError("The target path is a symbolic link.")
            if target.exists():
                raise ValueError(f"New file {relative} already exists in the target workspace.")
            if git_ignores_path(workspace, relative):
                raise ValueError(f"New file {relative} is ignored by the target repository.")
            base_hashes[relative] = None
            base_modes[relative] = None

        token_usage = re.findall(
            r"Tokens: ([\d,.]+(?:k|M)?) sent, ([\d,.]+(?:k|M)?) received", output
        )
        if token_usage:
            logger.info("Aider reported input={} and output={} tokens", *token_usage[-1])
        logger.info("Aider proposal latency={:.3f}s", perf_counter() - start)
        return PatchProposal(
            workspace_id=workspace.id,
            workspace_name=workspace.name,
            workspace_identity=identity,
            context_files=list(contents),
            context_hashes=context_hashes,
            context_modes=context_modes,
            patch=patch,
            affected_files=affected,
            base_hashes=base_hashes,
            base_modes=base_modes,
        )


def apply_patch(
    patch: str,
    settings: Settings,
    *,
    workspace_id: str,
    workspace_name: str,
    expected_identity: str,
    context_files: Sequence[str],
    context_hashes: dict[str, str],
    context_modes: dict[str, int],
    affected_files: Sequence[str],
    base_hashes: dict[str, str | None],
    base_modes: dict[str, int | None],
) -> None:
    workspace = resolve_workspace(workspace_id, settings)
    if workspace.name != workspace_name or workspace_identity(workspace) != expected_identity:
        raise ValueError("The target workspace identity changed after proposal generation.")
    if not workspace.is_git:
        raise ValueError("The target workspace is no longer a Git repository.")
    paths = [safe_relative_path(path) for path in affected_files]
    if (
        len(paths) != len(set(paths))
        or set(paths) != set(base_hashes)
        or set(paths) != set(base_modes)
    ):
        raise ValueError("The stored patch file list is invalid.")
    actual_paths: list[str]
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as file:
        file.write(patch)
        file.flush()
        actual_paths = _patch_paths(workspace.path, patch)
        if set(actual_paths) != set(paths):
            raise ValueError("The stored patch paths do not match the proposal.")

        for relative in context_files:
            safe_relative_path(relative)
            text, _size = read_workspace_file(workspace, relative)
            source = workspace.path.joinpath(*PurePosixPath(relative).parts)
            if _sha256(text.encode("utf-8")) != context_hashes.get(relative):
                raise ValueError(f"Context file {relative} changed after proposal generation.")
            if _mode(source) != context_modes.get(relative):
                raise ValueError(
                    f"Context file {relative} permissions changed after proposal generation."
                )

        for relative in paths:
            target = workspace_target_path(workspace, relative, allow_missing=True)
            if is_sensitive_path(relative):
                raise ValueError("The patch targets a sensitive file.")
            if base_hashes[relative] is None:
                if target.exists() or target.is_symlink():
                    raise ValueError(f"New file target {relative} now exists.")
                if git_ignores_path(workspace, relative):
                    raise ValueError(f"New file target {relative} is now ignored.")
                if git_ignores_path(workspace, relative):
                    raise ValueError(f"New file target {relative} is now ignored.")
            else:
                if target.is_symlink() or not target.is_file():
                    raise ValueError(f"Affected file {relative} is unavailable or a symbolic link.")
                if _sha256(target.read_bytes()) != base_hashes[relative]:
                    raise ValueError(f"Affected file {relative} changed after proposal generation.")
                if _mode(target) != base_modes[relative]:
                    raise ValueError(
                        f"Affected file {relative} permissions changed after proposal generation."
                    )

        git(workspace.path, "apply", "--check", "--binary", "--", file.name)
        if workspace_identity(workspace) != expected_identity:
            raise ValueError("The target workspace identity changed before patch application.")
        for relative in context_files:
            source = workspace.path.joinpath(*PurePosixPath(relative).parts)
            if _sha256(source.read_bytes()) != context_hashes[relative]:
                raise ValueError(f"Context file {relative} changed before patch application.")
            if _mode(source) != context_modes[relative]:
                raise ValueError(
                    f"Context file {relative} permissions changed before patch application."
                )
        for relative in paths:
            target = workspace_target_path(workspace, relative, allow_missing=True)
            if base_hashes[relative] is None:
                if target.exists() or target.is_symlink():
                    raise ValueError(f"New file target {relative} now exists.")
            elif (
                target.is_symlink()
                or not target.is_file()
                or _sha256(target.read_bytes()) != base_hashes[relative]
                or _mode(target) != base_modes[relative]
            ):
                raise ValueError(f"Affected file {relative} changed before patch application.")
        git(workspace.path, "apply", "--binary", "--", file.name)

    for relative in paths:
        target = workspace.path.joinpath(*PurePosixPath(relative).parts)
        if not target.is_file() or target.is_symlink():
            raise ValueError(f"Patch application did not produce regular file {relative}.")
        if _mode(target) != (base_modes[relative] or 0o644):
            raise ValueError("Patch application changed executable permissions.")
