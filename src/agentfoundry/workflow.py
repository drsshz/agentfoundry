"""One routed turn or approval decision per CLI invocation."""

from collections.abc import Sequence
from contextlib import closing
from operator import itemgetter
from time import perf_counter
from typing import Literal, Required, TypedDict, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph  # pyright: ignore[reportMissingTypeStubs]
from langgraph.types import Command, interrupt
from loguru import logger
from psycopg.conninfo import make_conninfo

from agentfoundry.coding import CodingContext, apply_patch, inspect_coding_context, propose_patch
from agentfoundry.inference.decider import DeciderClient, IntentCategory
from agentfoundry.inference.ollama import OllamaClient, OllamaMessage
from agentfoundry.metrics import (
    ROUTE_CONFIDENCE,
    ROUTE_DECISIONS,
    record_workflow_stage,
)
from agentfoundry.rag import ask_with_citations, format_answer
from agentfoundry.routing import route_request
from agentfoundry.settings import Settings
from agentfoundry.storage.postgres import connection_options
from agentfoundry.storage.qdrant import create_qdrant_client


class WorkflowState(TypedDict, total=False):
    request: Required[str]
    messages: list[dict[str, str]]
    document_ids: list[str]
    category: IntentCategory | None
    previous_category: IntentCategory | None
    confidence: float | None
    response: str
    citations: list[str]
    approval: Literal[
        "execution_pending",
        "execution_approved",
        "review_pending",
        "applying",
        "applied",
        "rejected",
    ] | None
    patch: str
    base_sha256: str
    workspace_id: str | None
    workspace_name: str | None
    workspace_identity: str | None
    context_files: list[str]
    context_hashes: dict[str, str]
    context_modes: dict[str, int]
    affected_files: list[str]
    base_hashes: dict[str, str | None]
    base_modes: dict[str, int | None]


class WorkflowSnapshot(TypedDict):
    values: WorkflowState
    pending_action: Literal["approve", "apply"] | None


def _snapshot(values: object, interrupts: object) -> WorkflowSnapshot:
    pending_action: Literal["approve", "apply"] | None = None
    if isinstance(interrupts, Sequence) and interrupts:
        items = cast(Sequence[object], interrupts)
        value = getattr(items[0], "value", None)
        if isinstance(value, dict):
            action = cast(dict[str, object], value).get("action")
            if action in ("approve", "apply"):
                pending_action = action
    return {"values": cast(WorkflowState, values), "pending_action": pending_action}


def _answer(
    state: WorkflowState, response: str, citations: list[str]
) -> dict[str, object]:
    messages = list(state.get("messages", []))
    if not messages or messages[-1] != {"role": "user", "content": state["request"]}:
        messages.append({"role": "user", "content": state["request"]})
    messages.append({"role": "assistant", "content": response})
    return {
        "response": response,
        "citations": citations,
        "messages": messages,
    }


def build_graph(settings: Settings) -> StateGraph[WorkflowState]:
    def route(state: WorkflowState) -> dict[str, object]:
        start = perf_counter()
        routing_request = state["request"]
        if state.get("previous_category") == "rag":
            previous = state.get("messages", [])[-4:]
            if previous:
                previous_context = "\n".join(
                    f"{item.get('role', 'user')}: {item.get('content', '')}"
                    for item in previous
                )
                routing_request = (
                    "This is a follow-up in a conversation grounded in the user's "
                    f"indexed documents. Prior conversation:\n{previous_context}\n"
                    f"Follow-up request: {state['request']}"
                )
        try:
            with DeciderClient(settings) as client:
                category, confidence = route_request(routing_request, client)
        except Exception:
            record_workflow_stage("decider", perf_counter() - start, "error")
            raise
        record_workflow_stage("decider", perf_counter() - start)
        ROUTE_DECISIONS.labels(category=category).inc()
        ROUTE_CONFIDENCE.observe(confidence)
        logger.info(
            "route={} confidence={} latency={:.3f}s", category, confidence, perf_counter() - start
        )
        update: dict[str, object] = {
            "category": category,
            "confidence": confidence,
            "approval": "execution_pending" if category == "code" else None,
        }
        messages = list(state.get("messages", []))
        if not messages or messages[-1] != {
            "role": "user",
            "content": state["request"],
        }:
            messages.append({"role": "user", "content": state["request"]})
        update["messages"] = messages
        if category == "code":
            workspace_id = state.get("workspace_id")
            if workspace_id is None:
                raise ValueError("Select a Git workspace before making a coding request.")
            context_files = state.get("context_files", [])
            context: CodingContext = inspect_coding_context(
                state["request"], settings, workspace_id, context_files
            )
            update.update(context)
        else:
            update.update(
                {
                    "workspace_id": None,
                    "workspace_name": None,
                    "workspace_identity": None,
                    "context_files": [],
                    "context_hashes": {},
                    "context_modes": {},
                }
            )
        return update

    def chat(state: WorkflowState) -> dict[str, object]:
        request = state["request"]
        remaining = settings.ollama_prompt_budget - len(request.encode())
        if remaining < 0:
            raise ValueError("Request exceeds the chat context budget.")
        prior = state.get("messages", [])[:-1]
        history: list[OllamaMessage] = []
        used = 0
        for item in reversed(prior):
            content = item.get("content", "")
            size = len(content.encode())
            if used + size > remaining:
                break
            history.append(OllamaMessage.model_validate(item))
            used += size
        history.reverse()
        start = perf_counter()
        try:
            with OllamaClient(settings) as client:
                response = client.chat(request, history=history).message.content.strip()
        except Exception:
            record_workflow_stage("chat", perf_counter() - start, "error")
            raise
        record_workflow_stage("chat", perf_counter() - start)
        logger.info("Generation {:.3f}s", perf_counter() - start)
        return _answer(state, response, [])

    def rag(state: WorkflowState) -> dict[str, object]:
        request = state["request"]
        start = perf_counter()
        try:
            with closing(create_qdrant_client(settings)) as db, OllamaClient(settings) as client:
                response, citations = ask_with_citations(
                    request,
                    settings,
                    db,
                    client,
                    document_ids=state.get("document_ids", []),
                    history=state.get("messages", [])[:-1],
                )
        except Exception:
            record_workflow_stage("rag", perf_counter() - start, "error")
            raise
        record_workflow_stage("rag", perf_counter() - start)
        return _answer(state, response, citations)

    def rejected(state: WorkflowState) -> Command[str]:
        message = "Request rejected. No code was changed."
        return Command(
            goto=END,
            update={
                "approval": "rejected",
                "response": message,
                "messages": _answer(state, message, [])['messages'],
                "patch": "",
                "base_sha256": "",
                "affected_files": [],
                "base_hashes": {},
                "base_modes": {},
            },
        )

    def code(state: WorkflowState) -> Command[str]:
        # LangGraph re-enters the interrupt nodes on resume. Keep all work in separate nodes.
        decision = interrupt(
            {
                "action": "approve",
                "request": state["request"],
                "workspace": state.get("workspace_name") or "Pricing Demo",
                "files": state.get("context_files", []),
            },
            response_schema=str,
        )
        if decision != "approve":
            record_workflow_stage("approval", 0, "rejected")
            return rejected(state)
        record_workflow_stage("approval", 0, "execution_approved")
        return Command(goto="propose", update={"approval": "execution_approved"})

    def propose(state: WorkflowState) -> dict[str, object]:
        workspace_id = state.get("workspace_id")
        if workspace_id is None:
            workspace_id, context_files = "demo", ["pricing.py"]
            expected_context = None
        else:
            context_files = state.get("context_files", [])
            expected_context = CodingContext(
                workspace_id=workspace_id,
                workspace_name=state.get("workspace_name") or "",
                workspace_identity=state.get("workspace_identity") or "",
                context_files=context_files,
                context_hashes=state.get("context_hashes", {}),
                context_modes=state.get("context_modes", {}),
            )
        start = perf_counter()
        try:
            proposal = propose_patch(
                state["request"],
                settings,
                workspace_id,
                context_files,
                expected_context=expected_context,
            )
        except Exception:
            record_workflow_stage("code_proposal", perf_counter() - start, "error")
            raise
        record_workflow_stage("code_proposal", perf_counter() - start)
        return {**proposal, "approval": "review_pending"}

    def review(state: WorkflowState) -> Command[str]:
        decision = interrupt(
            {
                "action": "apply",
                "request": state["request"],
                "workspace": state.get("workspace_name") or "Pricing Demo",
                "files": state.get("affected_files", []),
            },
            response_schema=str,
        )
        if decision != "apply":
            record_workflow_stage("approval", 0, "rejected")
            return rejected(state)
        record_workflow_stage("approval", 0, "modification_approved")
        return Command(goto="apply", update={"approval": "applying"})

    def apply(state: WorkflowState) -> dict[str, object]:
        start = perf_counter()
        workspace_id = state.get("workspace_id") or "demo"
        if state.get("workspace_id") is None:
            legacy = inspect_coding_context(
                state["request"], settings, workspace_id, ["pricing.py"]
            )
            if state.get("base_sha256", "") != legacy["context_hashes"].get("pricing.py"):
                raise ValueError("pricing.py changed after the legacy proposal was generated.")
            workspace_name = legacy["workspace_name"]
            expected_identity = legacy["workspace_identity"]
            context_files = ["pricing.py"]
            context_hashes = legacy["context_hashes"]
            context_modes = legacy["context_modes"]
            affected_files = ["pricing.py"]
            base_hashes: dict[str, str | None] = {
                "pricing.py": state.get("base_sha256", "")
            }
            base_modes: dict[str, int | None] = {"pricing.py": context_modes["pricing.py"]}
        else:
            workspace_name = state.get("workspace_name") or ""
            expected_identity = state.get("workspace_identity") or ""
            context_files = state.get("context_files", [])
            context_hashes = state.get("context_hashes", {})
            context_modes = state.get("context_modes", {})
            affected_files = state.get("affected_files", [])
            base_hashes = state.get("base_hashes", {})
            base_modes = state.get("base_modes", {})
        try:
            apply_patch(
                state.get("patch", ""),
                settings,
                workspace_id=workspace_id,
                workspace_name=workspace_name,
                expected_identity=expected_identity,
                context_files=context_files,
                context_hashes=context_hashes,
                context_modes=context_modes,
                affected_files=affected_files,
                base_hashes=base_hashes,
                base_modes=base_modes,
            )
        except Exception:
            record_workflow_stage("patch_apply", perf_counter() - start, "error")
            raise
        record_workflow_stage("patch_apply", perf_counter() - start)
        logger.info("Patch application {:.3f}s", perf_counter() - start)
        affected = ", ".join(affected_files)
        return {
            "approval": "applied",
            "response": f"Patch applied to {workspace_name}: {affected}.",
            "messages": _answer(
                state, f"Patch applied to {workspace_name}: {affected}.", []
            )["messages"],
        }

    graph = StateGraph(WorkflowState)
    # LangGraph's overloads leave optional generic arguments untyped.
    for node in (route, chat, rag, code, propose, review, apply):
        graph.add_node(node)  # pyright: ignore[reportUnknownMemberType]
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", itemgetter("category"), ["chat", "rag", "code"])
    graph.add_edge("propose", "review")
    for branch in ("chat", "rag", "apply"):
        graph.add_edge(branch, END)
    return graph


def invoke_workflow(
    settings: Settings,
    thread_id: str,
    request: str | None,
    resume: str | None,
    workspace_id: str | None = None,
    context_files: Sequence[str] = (),
    conversation_messages: Sequence[dict[str, str]] | None = None,
    document_ids: Sequence[str] | None = None,
) -> WorkflowSnapshot:
    start = perf_counter()
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    conninfo = make_conninfo("", **connection_options(settings))
    with PostgresSaver.from_conn_string(conninfo) as saver:
        saver.setup()
        setup = perf_counter() - start
        record_workflow_stage("checkpoint_setup", setup)
        graph = build_graph(settings).compile(  # pyright: ignore[reportUnknownMemberType]
            checkpointer=saver
        )
        reading = perf_counter()
        checkpoint = graph.get_state(config)
        pending = checkpoint.interrupts
        previous_category = checkpoint.values.get("category")
        read_seconds = perf_counter() - reading
        record_workflow_stage("checkpoint_read", read_seconds)
        logger.info("Checkpoint setup {:.3f}s, read {:.3f}s", setup, read_seconds)
        if resume is not None:
            if not pending:
                raise ValueError("No approval is pending for this thread.")
            expected = pending[0].value.get("action", "approve")
            if request is not None or resume not in (expected, "reject"):
                raise ValueError(f"Resume with {expected} or reject only.")
            action = Command[str](resume=resume)
        else:
            if pending:
                raise ValueError("Resolve the pending approval with --resume first.")
            if not request or not request.strip():
                raise ValueError("Provide a non-empty request.")
            action = WorkflowState(
                request=request.strip(),
                category=None,
                previous_category=previous_category,
                confidence=None,
                response="",
                citations=[],
                approval=None,
                patch="",
                base_sha256="",
                workspace_id=workspace_id,
                context_files=list(context_files),
                workspace_name=None,
                workspace_identity=None,
                context_hashes={},
                context_modes={},
                affected_files=[],
                base_hashes={},
                base_modes={},
            )
            if conversation_messages is not None:
                action["messages"] = list(conversation_messages)
            if document_ids is not None:
                action["document_ids"] = list(document_ids)
        graph.invoke(  # pyright: ignore[reportUnknownMemberType]
            action, config, durability="sync", version="v2"
        )
        state = graph.get_state(config)
    logger.info("Workflow total={:.3f}s", perf_counter() - start)
    record_workflow_stage("workflow_total", perf_counter() - start)
    return _snapshot(state.values, state.interrupts)


def read_workflow(settings: Settings, thread_id: str) -> WorkflowSnapshot | None:
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    conninfo = make_conninfo("", **connection_options(settings))
    with PostgresSaver.from_conn_string(conninfo) as saver:
        saver.setup()
        graph = build_graph(settings).compile(  # pyright: ignore[reportUnknownMemberType]
            checkpointer=saver
        )
        state = graph.get_state(config)
    if not state.values:
        return None
    return _snapshot(state.values, state.interrupts)


def read_workflow_messages(settings: Settings, thread_id: str) -> list[dict[str, object]]:
    """Recover a readable transcript from existing checkpoints without rewriting them."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    conninfo = make_conninfo("", **connection_options(settings))
    with PostgresSaver.from_conn_string(conninfo) as saver:
        saver.setup()
        graph = build_graph(settings).compile(  # pyright: ignore[reportUnknownMemberType]
            checkpointer=saver
        )
        snapshots = list(graph.get_state_history(config))

    transcript: list[dict[str, object]] = []
    for snapshot in reversed(snapshots):
        values = cast(WorkflowState, snapshot.values)
        candidate = values.get("messages", [])
        normalized: list[dict[str, object]] = []
        for item in candidate:
            role, content = item.get("role", ""), item.get("content", "")
            if role in {"user", "assistant"}:
                normalized.append({"role": role, "content": content})
        if not normalized:
            continue
        if len(normalized) >= len(transcript) and normalized[: len(transcript)] == transcript:
            transcript = normalized
        elif normalized != transcript[-len(normalized) :]:
            transcript.extend(normalized)
        citations = values.get("citations", [])
        if transcript and transcript[-1].get("role") == "assistant" and citations:
            transcript[-1]["citations"] = citations
    return transcript


def run_workflow(
    settings: Settings, thread_id: str, request: str | None, resume: str | None
) -> str:
    # Keep the standalone CLI's historical demo target; the web workflow
    # requires an explicitly selected workspace for coding requests.
    snapshot = invoke_workflow(
        settings,
        thread_id,
        request,
        resume,
        "demo" if request is not None else None,
        ["pricing.py"] if request is not None else [],
    )
    values = snapshot["values"]
    expected = snapshot["pending_action"]
    if expected is not None:
        diff = values.get("patch", "") if expected == "apply" else ""
        return (
            f"Approval required for {values['request']}\n{diff}"
            f"Use --resume {expected} or --resume reject with --thread-id {thread_id}"
        )
    return format_answer(values.get("response", ""), values.get("citations", []))
