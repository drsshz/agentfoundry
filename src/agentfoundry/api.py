"""HTTP API and small browser interface for AgentFoundry."""

from contextlib import closing
from datetime import datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal, cast

import psycopg
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from loguru import logger
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest
from pydantic import BaseModel, Field
from pypdf.errors import DependencyError, PyPdfError
from qdrant_client.http.exceptions import ApiException
from starlette.middleware.base import RequestResponseEndpoint

from agentfoundry import conversations
from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.inference.ollama import OllamaClient
from agentfoundry.logging import configure_logging
from agentfoundry.metrics import HTTP_IN_FLIGHT, HTTP_REQUEST_SECONDS, HTTP_REQUESTS
from agentfoundry.rag import delete_document, ingest_pdf, list_documents
from agentfoundry.settings import Settings
from agentfoundry.storage.qdrant import create_qdrant_client
from agentfoundry.workflow import (
    WorkflowSnapshot,
    WorkflowState,
    invoke_workflow,
    read_workflow,
    read_workflow_messages,
)
from agentfoundry.workspaces import (
    list_workspaces,
    read_workspace_file,
    resolve_workspace,
    workspace_status,
    workspace_tree,
)

WEB_ROOT = Path(__file__).with_name("web")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
INFERENCE_LOCK = Lock()
ApprovalAction = Literal["approve", "apply", "reject"]
WorkflowStatus = Literal[
    "new",
    "completed",
    "execution_approval_pending",
    "modification_approval_pending",
    "rejected",
    "applied",
]

settings = Settings()
configure_logging(settings)
app = FastAPI(title="AgentFoundry", version="0.1.0")


@app.middleware("http")
async def collect_http_metrics(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    if request.url.path == "/metrics":
        return await call_next(request)
    method = request.method
    HTTP_IN_FLIGHT.inc()
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        metric_path = path if isinstance(path, str) else "unmatched"
        HTTP_REQUESTS.labels(method=method, path=metric_path, status=str(status)).inc()
        HTTP_REQUEST_SECONDS.labels(method=method, path=metric_path).observe(
            perf_counter() - start
        )
        HTTP_IN_FLIGHT.dec()


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=12_000)
    workspace_id: str | None = Field(default=None, max_length=64)
    context_files: list[str] = Field(default_factory=list, max_length=8)
    document_ids: list[str] = Field(default_factory=list, max_length=32)


class ResumeRequest(BaseModel):
    action: ApprovalAction


class MessageView(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    citations: list[str] = Field(default_factory=list)


class ThreadResponse(BaseModel):
    thread_id: str
    status: WorkflowStatus
    route: Literal["chat", "rag", "code"] | None = None
    confidence: float | None = None
    request: str | None = None
    response: str = ""
    citations: list[str]
    messages: list[MessageView]
    pending_approval: Literal["execution", "modification"] | None = None
    pending_action: Literal["approve", "apply"] | None = None
    permitted_actions: list[ApprovalAction]
    diff: str = ""
    latency_seconds: float | None = None
    workspace_id: str | None = None
    workspace_name: str | None = None
    context_files: list[str]
    affected_files: list[str]
    document_ids: list[str] = Field(default_factory=list)


class ConversationView(BaseModel):
    thread_id: str
    title: str
    workspace_id: str | None = None
    document_ids: list[str]
    message_count: int
    created_at: datetime
    updated_at: datetime


class DocumentResponse(BaseModel):
    document_name: str
    result: str


class DocumentView(BaseModel):
    document_id: str
    document_name: str
    page_count: int
    chunk_count: int


class WorkspaceView(BaseModel):
    id: str
    name: str
    is_git: bool
    is_demo: bool
    storage_location: str | None = None


class WorkspaceFileView(BaseModel):
    workspace_id: str
    path: str
    content: str
    size_bytes: int
    line_count: int


def thread_response(
    thread_id: str, snapshot: WorkflowSnapshot | None, latency: float | None = None
) -> ThreadResponse:
    if snapshot is None:
        return ThreadResponse(
            thread_id=thread_id,
            status="new",
            citations=[],
            messages=[],
            permitted_actions=[],
            context_files=[],
            affected_files=[],
            document_ids=[],
        )

    values = snapshot["values"]
    pending = snapshot["pending_action"]
    approval = values.get("approval")
    if pending == "approve":
        status: WorkflowStatus = "execution_approval_pending"
        actions: list[ApprovalAction] = ["approve", "reject"]
        pending_approval: Literal["execution", "modification"] | None = "execution"
    elif pending == "apply":
        status = "modification_approval_pending"
        actions = ["apply", "reject"]
        pending_approval = "modification"
    elif approval == "rejected":
        status, actions, pending_approval = "rejected", [], None
    elif approval == "applied":
        status, actions, pending_approval = "applied", [], None
    else:
        status, actions, pending_approval = "completed", [], None

    messages = [MessageView.model_validate(message) for message in values.get("messages", [])]
    request = values.get("request")
    response = values.get("response", "")
    has_current_pair = (
        len(messages) >= 2
        and messages[-2].role == "user"
        and messages[-2].content == request
        and messages[-1].role == "assistant"
        and messages[-1].content == response
    )
    has_current_user = bool(
        messages and messages[-1].role == "user" and messages[-1].content == request
    )
    if request and not has_current_pair:
        if not has_current_user:
            messages.append(MessageView(role="user", content=request))
        if pending is None and response:
            messages.append(MessageView(role="assistant", content=response))

    return ThreadResponse(
        thread_id=thread_id,
        status=status,
        route=values.get("category"),
        confidence=values.get("confidence"),
        request=request,
        response=response,
        citations=values.get("citations", []),
        messages=messages,
        pending_approval=pending_approval,
        pending_action=pending,
        permitted_actions=actions,
        diff=values.get("patch", "") if pending == "apply" else "",
        latency_seconds=latency,
        workspace_id=values.get("workspace_id"),
        workspace_name=values.get("workspace_name"),
        context_files=values.get("context_files", []),
        affected_files=values.get("affected_files", []),
        document_ids=values.get("document_ids", []),
    )


def _saved_messages(thread_id: str) -> list[dict[str, object]]:
    stored = conversations.get(settings, thread_id)
    if stored is not None:
        return cast(list[dict[str, object]], stored.get("messages", []))
    return read_workflow_messages(settings, thread_id)


def _persist_thread(
    thread_id: str,
    snapshot: WorkflowSnapshot,
    *,
    workspace_id: str | None = None,
) -> None:
    values = snapshot["values"]
    previous = conversations.get(settings, thread_id)
    old_value: object = previous.get("messages", []) if previous is not None else []
    old_messages = cast(list[dict[str, object]], old_value)
    candidate = values.get("messages", [])
    merged: list[dict[str, object]] = [
        {"role": item.get("role", ""), "content": item.get("content", "")}
        for item in candidate
    ]
    old_plain: list[dict[str, object]] = [
        {"role": item.get("role", ""), "content": item.get("content", "")}
        for item in old_messages
    ]
    if old_plain and merged[: len(old_plain)] != old_plain:
        merged = old_plain + [item for item in merged if item not in old_plain[-2:]]
    for index, message in enumerate(merged):
        if index < len(old_messages):
            previous_citations = old_messages[index].get("citations", [])
            if previous_citations:
                message["citations"] = previous_citations
        if (
            message.get("role") == "assistant"
            and message.get("content") == values.get("response")
            and index == len(merged) - 1
        ):
            message["citations"] = values.get("citations", [])
    conversations.save(
        settings,
        thread_id,
        merged,
        workspace_id=values.get("workspace_id") or workspace_id,
        document_ids=values.get("document_ids", []),
    )


def _thread_with_history(
    thread_id: str,
    snapshot: WorkflowSnapshot | None,
    latency: float | None = None,
) -> ThreadResponse:
    response = thread_response(thread_id, snapshot, latency)
    stored = conversations.get(settings, thread_id)
    stored_messages: object = stored.get("messages", []) if stored is not None else []
    if not stored_messages:
        messages: list[dict[str, object]] = read_workflow_messages(settings, thread_id)
        if not messages and snapshot is not None:
            request = snapshot["values"].get("request")
            if request:
                messages = [{"role": "user", "content": cast(object, request)}]
        if messages:
            values: WorkflowState = (
                snapshot["values"] if snapshot is not None else cast(WorkflowState, {})
            )
            conversations.save(
                settings,
                thread_id,
                messages,
                workspace_id=values.get("workspace_id"),
                document_ids=values.get("document_ids", []),
            )
            stored = conversations.get(settings, thread_id)
    if stored is not None and isinstance(stored.get("messages"), list):
        raw_messages = cast(list[object], stored["messages"])
        response.messages = [
            MessageView.model_validate(message)
            for message in raw_messages
            if isinstance(message, dict)
        ]
        document_ids = stored.get("document_ids", [])
        if isinstance(document_ids, list):
            raw_ids = cast(list[object], document_ids)
            response.document_ids = [item for item in raw_ids if isinstance(item, str)]
        if response.workspace_id is None:
            workspace_id = stored.get("workspace_id")
            response.workspace_id = workspace_id if isinstance(workspace_id, str) else None
    if snapshot is not None:
        values = snapshot["values"]
        request, answer = values.get("request"), values.get("response", "")
        if request and not any(
            message.role == "user" and message.content == request
            for message in response.messages[-2:]
        ):
            response.messages.append(MessageView(role="user", content=request))
        if answer and not any(
            message.role == "assistant" and message.content == answer
            for message in response.messages[-2:]
        ):
            response.messages.append(
                MessageView(
                    role="assistant",
                    content=answer,
                    citations=values.get("citations", []),
                )
            )
    return response


def _workflow_error(error: Exception, *, resume: bool = False) -> HTTPException:
    if isinstance(error, (psycopg.Error, ApiException)):
        logger.error("Workflow storage failure ({})", type(error).__name__)
        return HTTPException(status_code=503, detail="A storage service is unavailable.")
    if isinstance(error, InferenceServiceError):
        return HTTPException(status_code=502, detail=str(error))
    return HTTPException(status_code=409 if resume else 422, detail=str(error))


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html", media_type="text/html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/workspaces", response_model=list[WorkspaceView])
def get_workspaces() -> list[WorkspaceView]:
    return [
        WorkspaceView(
            id=workspace.id,
            name=workspace.name,
            is_git=workspace.is_git,
            is_demo=workspace.is_demo,
            storage_location=str(workspace.path),
        )
        for workspace in list_workspaces(settings)
    ]


@app.get("/api/workspaces/{workspace_id}/tree")
def get_workspace_tree(
    workspace_id: str, path: str = ""
) -> dict[str, object]:
    try:
        workspace = resolve_workspace(workspace_id, settings)
        entries = workspace_tree(workspace, path)
    except ValueError:
        raise HTTPException(status_code=404, detail="Workspace path is unavailable.") from None
    return {
        "workspace_id": workspace.id,
        "workspace_name": workspace.name,
        "path": path,
        "entries": entries,
    }


@app.get("/api/workspaces/{workspace_id}/files", response_model=WorkspaceFileView)
def get_workspace_file(
    workspace_id: str, path: str
) -> WorkspaceFileView:
    try:
        workspace = resolve_workspace(workspace_id, settings)
        content, size = read_workspace_file(workspace, path)
    except ValueError:
        raise HTTPException(status_code=404, detail="Workspace file is unavailable.") from None
    return WorkspaceFileView(
        workspace_id=workspace.id,
        path=path,
        content=content,
        size_bytes=size,
        line_count=len(content.splitlines()),
    )


@app.get("/api/workspaces/{workspace_id}/status")
def get_workspace_status(workspace_id: str) -> dict[str, object]:
    try:
        workspace = resolve_workspace(workspace_id, settings)
        status = workspace_status(workspace)
    except ValueError:
        raise HTTPException(status_code=404, detail="Workspace is unavailable.") from None
    return {
        "workspace_id": workspace.id,
        "workspace_name": workspace.name,
        "storage_location": str(workspace.path),
        **status,
    }


@app.post("/api/chat", response_model=ThreadResponse)
def chat(body: ChatRequest) -> ThreadResponse:
    thread_id = body.thread_id.strip()
    message = body.message.strip()
    if not thread_id or not message:
        raise HTTPException(status_code=422, detail="Thread ID and message must not be blank.")
    if body.workspace_id:
        try:
            resolve_workspace(body.workspace_id, settings)
        except ValueError:
            raise HTTPException(status_code=404, detail="Workspace is unavailable.") from None
    start = perf_counter()
    try:
        prior_messages = _saved_messages(thread_id)
        with INFERENCE_LOCK:
            snapshot = invoke_workflow(
                settings,
                thread_id,
                message,
                None,
                body.workspace_id,
                body.context_files,
                conversation_messages=[
                    {"role": str(item.get("role")), "content": str(item.get("content", ""))}
                    for item in prior_messages
                ],
                document_ids=body.document_ids,
            )
        _persist_thread(thread_id, snapshot, workspace_id=body.workspace_id)
    except HTTPException:
        raise
    except (ValueError, InferenceServiceError, psycopg.Error, ApiException) as error:
        raise _workflow_error(error) from None
    return _thread_with_history(thread_id, snapshot, perf_counter() - start)


@app.get("/api/threads/{thread_id}", response_model=ThreadResponse)
def get_thread(thread_id: str) -> ThreadResponse:
    thread_id = thread_id.strip()
    if not thread_id or len(thread_id) > 128:
        raise HTTPException(status_code=422, detail="Invalid thread ID.")
    try:
        snapshot = read_workflow(settings, thread_id)
        return _thread_with_history(thread_id, snapshot)
    except HTTPException:
        raise
    except (psycopg.Error, ApiException) as error:
        raise _workflow_error(error) from None


@app.post("/api/threads/{thread_id}/resume", response_model=ThreadResponse)
def resume_thread(thread_id: str, body: ResumeRequest) -> ThreadResponse:
    thread_id = thread_id.strip()
    if not thread_id or len(thread_id) > 128:
        raise HTTPException(status_code=422, detail="Invalid thread ID.")
    try:
        snapshot_before = read_workflow(settings, thread_id)
    except (psycopg.Error, ApiException) as error:
        raise _workflow_error(error, resume=True) from None
    if snapshot_before is not None:
        workspace_id = snapshot_before["values"].get("workspace_id")
        if isinstance(workspace_id, str):
            try:
                resolve_workspace(workspace_id, settings)
            except ValueError:
                raise HTTPException(
                    status_code=409,
                    detail="The workflow workspace is no longer available.",
                ) from None

    start = perf_counter()
    try:
        with INFERENCE_LOCK:
            snapshot = invoke_workflow(settings, thread_id, None, body.action)
        _persist_thread(thread_id, snapshot)
    except (ValueError, InferenceServiceError, psycopg.Error, ApiException) as error:
        raise _workflow_error(error, resume=True) from None
    return _thread_with_history(thread_id, snapshot, perf_counter() - start)


@app.get("/api/conversations", response_model=list[ConversationView])
def get_conversations() -> list[ConversationView]:
    try:
        known = {item["thread_id"] for item in conversations.list_all(settings)}
        for thread_id in conversations.checkpoint_thread_ids(settings):
            if thread_id in known:
                continue
            transcript: list[dict[str, object]] = read_workflow_messages(settings, thread_id)
            snapshot = read_workflow(settings, thread_id)
            if not transcript and snapshot is not None:
                request_text = snapshot["values"].get("request")
                if request_text:
                    transcript = [{"role": "user", "content": request_text}]
            if transcript:
                values: WorkflowState = (
                    snapshot["values"] if snapshot is not None else cast(WorkflowState, {})
                )
                conversations.save(
                    settings,
                    thread_id,
                    transcript,
                    workspace_id=values.get("workspace_id"),
                    document_ids=values.get("document_ids", []),
                )
        return [
            ConversationView.model_validate(item)
            for item in conversations.list_all(settings)
        ]
    except (psycopg.Error, ApiException) as error:
        raise _workflow_error(error) from None


@app.post("/api/documents", response_model=DocumentResponse)
def upload_document(file: Annotated[UploadFile, File()]) -> DocumentResponse:
    original_name = file.filename or ""
    document_name = PurePosixPath(original_name.replace("\\", "/")).name
    if not document_name or "\0" in document_name or not document_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Upload a PDF file.")
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF uploads are limited to 10 MiB.")

    try:
        with TemporaryDirectory(prefix="agentfoundry-upload-") as directory:
            path = Path(directory) / document_name
            size = 0
            header = b""
            with path.open("wb") as output:
                while chunk := file.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413, detail="PDF uploads are limited to 10 MiB."
                        )
                    if not header:
                        header = chunk[:5]
                    output.write(chunk)
            if not header.startswith(b"%PDF-"):
                raise HTTPException(status_code=400, detail="The uploaded file is not a PDF.")
            with INFERENCE_LOCK, closing(create_qdrant_client(settings)) as qdrant, OllamaClient(
                settings
            ) as ollama:
                result = ingest_pdf(path, settings, qdrant, ollama)
    except HTTPException:
        raise
    except (OSError, PyPdfError, DependencyError, ValueError, ApiException) as error:
        raise HTTPException(status_code=422, detail=f"PDF ingestion failed: {error}") from None
    except InferenceServiceError as error:
        raise HTTPException(status_code=502, detail=str(error)) from None
    return DocumentResponse(document_name=document_name, result=result)


@app.get("/api/documents", response_model=list[DocumentView])
def get_documents() -> list[DocumentView]:
    try:
        with closing(create_qdrant_client(settings)) as qdrant:
            return [DocumentView.model_validate(item) for item in list_documents(qdrant)]
    except ApiException as error:
        raise _workflow_error(error) from None


@app.delete("/api/documents/{document_id}", status_code=204)
def remove_document(document_id: str) -> None:
    try:
        with closing(create_qdrant_client(settings)) as qdrant:
            delete_document(qdrant, document_id)
    except (ValueError, ApiException) as error:
        if isinstance(error, ValueError):
            raise HTTPException(status_code=422, detail=str(error)) from None
        raise _workflow_error(error) from None
