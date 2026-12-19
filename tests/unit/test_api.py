from pathlib import Path
from typing import Literal, Self, cast
from unittest.mock import patch

import psycopg
import pytest
from fastapi.testclient import TestClient
from pytest import MonkeyPatch
from qdrant_client import QdrantClient

from agentfoundry import api
from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.settings import Settings
from agentfoundry.workflow import WorkflowSnapshot, WorkflowState

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def mock_conversation_storage(monkeypatch: MonkeyPatch) -> None:
    def saved_messages(_thread_id: str) -> list[dict[str, object]]:
        return []

    def persist_thread(
        _thread_id: str,
        _snapshot: WorkflowSnapshot,
        *,
        workspace_id: str | None = None,
    ) -> None:
        del workspace_id

    def thread_with_history(
        thread_id: str,
        state: WorkflowSnapshot | None,
        latency: float | None = None,
    ) -> api.ThreadResponse:
        return api.thread_response(thread_id, state, latency)

    def no_conversation(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(api, "_saved_messages", saved_messages)
    monkeypatch.setattr(api, "_persist_thread", persist_thread)
    monkeypatch.setattr(api, "_thread_with_history", thread_with_history)
    monkeypatch.setattr(api, "read_workflow", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(api.conversations, "get", no_conversation)
    monkeypatch.setattr(api.conversations, "save", no_conversation)


def snapshot(
    *, pending: str | None = None, approval: str | None = None
) -> WorkflowSnapshot:
    values: WorkflowState = {
        "request": "What is in the document?",
        "messages": [
            {"role": "user", "content": "What is in the document?"},
            {"role": "assistant", "content": "The answer is 42."},
        ],
        "category": "rag",
        "confidence": 0.94,
        "response": "The answer is 42.",
        "citations": ["[1] sample.pdf, page 2"],
        "approval": cast(
            Literal[
                "execution_pending",
                "execution_approved",
                "review_pending",
                "applying",
                "applied",
                "rejected",
            ]
            | None,
            approval,
        ),
        "patch": "diff --git a/pricing.py b/pricing.py\n+total = 42\n",
    }
    return {
        "values": values,
        "pending_action": cast(Literal["approve", "apply"] | None, pending),
    }


def test_root_and_health() -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "AgentFoundry" in page.text
    assert "textContent" in page.text
    assert "innerHTML" not in page.text
    assert client.get("/health").json() == {"status": "ok"}


def test_metrics_endpoint_exposes_low_cardinality_http_metrics() -> None:
    client.get("/health")
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "agentfoundry_http_requests_total" in response.text
    assert 'path="/health"' in response.text
    assert 'status="200"' in response.text


def test_new_thread_and_persisted_thread_read() -> None:
    with patch("agentfoundry.api.read_workflow", return_value=None):
        assert client.get("/api/threads/new-thread").json()["status"] == "new"
    with patch("agentfoundry.api.read_workflow", return_value=snapshot()):
        result = client.get("/api/threads/saved-thread").json()
    assert result["status"] == "completed"
    assert result["route"] == "rag"
    assert result["confidence"] == 0.94
    assert result["citations"] == ["[1] sample.pdf, page 2"]
    assert result["messages"][-1]["content"] == "The answer is 42."
    assert len(result["messages"]) == 2


def test_execution_approval_and_review_state() -> None:
    execution = snapshot(pending="approve", approval="execution_pending")
    execution["values"]["request"] = "Change pricing.py"
    execution["values"]["response"] = ""
    response = api.thread_response("t", execution)
    assert response.status == "execution_approval_pending"
    assert response.pending_approval == "execution"
    assert response.permitted_actions == ["approve", "reject"]
    assert response.diff == ""
    assert response.messages[-1].content == "Change pricing.py"
    review = snapshot(pending="apply", approval="review_pending")
    response = api.thread_response("t", review)
    assert response.status == "modification_approval_pending"
    assert response.pending_approval == "modification"
    assert response.permitted_actions == ["apply", "reject"]
    assert response.diff.startswith("diff --git")
    assert api.thread_response("t", snapshot(approval="rejected")).status == "rejected"
    assert api.thread_response("t", snapshot(approval="applied")).status == "applied"


def test_approval_state_shows_saved_workspace_and_affected_files() -> None:
    review = snapshot(pending="apply", approval="review_pending")
    review["values"].update(
        {
            "workspace_id": "workspace-alpha",
            "workspace_name": "Alpha Project",
            "context_files": ["src/a.py", "src/b.py"],
            "affected_files": ["src/a.py", "src/new.py"],
        }
    )
    response = api.thread_response("t", review)
    assert response.workspace_id == "workspace-alpha"
    assert response.workspace_name == "Alpha Project"
    assert response.context_files == ["src/a.py", "src/b.py"]
    assert response.affected_files == ["src/a.py", "src/new.py"]


def test_chat_and_resume_call_shared_workflow_functions() -> None:
    with patch("agentfoundry.api.invoke_workflow", return_value=snapshot()) as invoke:
        response = client.post(
            "/api/chat", json={"thread_id": "chat-1", "message": "Question"}
        )
    assert response.status_code == 200
    assert response.json()["response"] == "The answer is 42."
    assert invoke.call_args.args[1:] == ("chat-1", "Question", None, None, [])

    pending = snapshot(pending="approve", approval="execution_pending")
    with patch("agentfoundry.api.invoke_workflow", return_value=pending) as invoke:
        response = client.post(
            "/api/threads/thread-2/resume",
            json={"action": "approve"},
            headers={"x-agentfoundry-request": "1"},
        )
    assert response.status_code == 200
    assert response.json()["pending_action"] == "approve"
    assert invoke.call_args.args[1:] == ("thread-2", None, "approve")


def test_chat_sends_selected_workspace_and_context_files_only_on_new_request(
    monkeypatch: MonkeyPatch,
) -> None:
    from agentfoundry.workspaces import Workspace

    monkeypatch.setattr(
        api,
        "resolve_workspace",
        lambda workspace_id, _settings: Workspace(workspace_id, "Alpha", Path("/tmp/alpha"), False),
    )
    with patch("agentfoundry.api.invoke_workflow", return_value=snapshot()) as invoke:
        response = client.post(
            "/api/chat",
            json={
                "thread_id": "workspace-chat",
                "message": "Change these files",
                "workspace_id": "workspace-alpha",
                "context_files": ["src/a.py", "src/b.py"],
            },
        )
    assert response.status_code == 200
    assert invoke.call_args.args[1:] == (
        "workspace-chat",
        "Change these files",
        None,
        "workspace-alpha",
        ["src/a.py", "src/b.py"],
    )


def test_workflow_errors_do_not_expose_backend_credentials() -> None:
    with patch(
        "agentfoundry.api.invoke_workflow",
        side_effect=ValueError("No approval is pending"),
    ):
        response = client.post(
            "/api/threads/missing/resume",
            json={"action": "apply"},
            headers={"x-agentfoundry-request": "1"},
        )
    assert response.status_code == 409
    assert "No approval" in response.json()["detail"]
    with patch(
        "agentfoundry.api.invoke_workflow",
        side_effect=InferenceServiceError("model unavailable"),
    ):
        response = client.post("/api/chat", json={"thread_id": "t", "message": "hello"})
    assert response.status_code == 502
    assert response.json()["detail"] == "model unavailable"


def test_blank_chat_and_invalid_thread_ids_are_rejected() -> None:
    response = client.post("/api/chat", json={"thread_id": "t", "message": "   "})
    assert response.status_code == 422
    assert client.get("/api/threads/%20").status_code == 422
    assert client.post("/api/threads/%20/resume", json={"action": "reject"}).status_code == 422


def test_workspace_api_lists_projects_and_blocks_unauthorized_paths(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    root = tmp_path / "authorized"
    project = root / "fixture"
    (project / "src").mkdir(parents=True)
    (project / "src/main.py").write_text("print('safe')\n", encoding="utf-8")
    (project / ".env").write_text("SECRET=value\n", encoding="utf-8")
    (root / "second").mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("print('outside')\n", encoding="utf-8")
    (project / "escape.py").symlink_to(outside)
    monkeypatch.setattr(api, "settings", Settings(workspace_root=root))

    listed = client.get("/api/workspaces")
    assert listed.status_code == 200
    assert {workspace["name"] for workspace in listed.json()} == {"fixture", "second"}
    workspace_id = next(
        workspace["id"] for workspace in listed.json() if workspace["name"] == "fixture"
    )
    tree = client.get(f"/api/workspaces/{workspace_id}/tree")
    assert [entry["name"] for entry in tree.json()["entries"]] == ["src"]
    content = client.get(
        f"/api/workspaces/{workspace_id}/files", params={"path": "src/main.py"}
    )
    assert content.json()["content"] == "print('safe')\n"
    for path in ("../outside.py", ".env", "escape.py"):
        assert client.get(
            f"/api/workspaces/{workspace_id}/files", params={"path": path}
        ).status_code == 404
    assert client.get("/api/workspaces/../../etc/tree").status_code == 404


def test_thread_storage_failure_is_reported_as_unavailable() -> None:
    with patch("agentfoundry.api.read_workflow", side_effect=psycopg.OperationalError("offline")):
        response = client.get("/api/threads/thread-3")
    assert response.status_code == 503
    assert response.json()["detail"] == "A storage service is unavailable."


def test_pdf_upload_preserves_safe_filename_and_deletes_temporary_file() -> None:
    captured: dict[str, Path] = {}

    class FakeQdrant:
        def close(self) -> None:
            return None

    class FakeOllama:
        def __init__(self, _settings: Settings) -> None:
            return None

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def ingest(path: Path, _settings: Settings, _qdrant: object, _ollama: object) -> str:
        captured["path"] = path
        assert path.name == "sample.pdf"
        assert path.read_bytes().startswith(b"%PDF-")
        return "Indexed sample.pdf (1 pages, 1 chunks)"

    with (
        patch(
            "agentfoundry.api.create_qdrant_client",
            return_value=cast(QdrantClient, FakeQdrant()),
        ),
        patch("agentfoundry.api.OllamaClient", FakeOllama),
        patch("agentfoundry.api.ingest_pdf", side_effect=ingest),
    ):
        response = client.post(
            "/api/documents",
            files={"file": ("../sample.pdf", b"%PDF-1.4\n", "application/pdf")},
        )
    assert response.status_code == 200
    assert response.json() == {
        "document_name": "sample.pdf",
        "result": "Indexed sample.pdf (1 pages, 1 chunks)",
    }
    assert not captured["path"].exists()


def test_pdf_upload_rejects_bad_type_and_oversize(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 4)
    bad_type = client.post("/api/documents", files={"file": ("note.txt", b"hello", "text/plain")})
    assert bad_type.status_code == 415
    too_large = client.post(
        "/api/documents", files={"file": ("large.pdf", b"%PDF-1234", "application/pdf")}
    )
    assert too_large.status_code == 413
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10 * 1024 * 1024)
    invalid_pdf = client.post(
        "/api/documents", files={"file": ("invalid.pdf", b"not a PDF", "application/pdf")}
    )
    assert invalid_pdf.status_code == 400
