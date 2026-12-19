from collections.abc import Iterator
from typing import Self, cast
from unittest.mock import patch

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from qdrant_client import QdrantClient

from agentfoundry import main
from agentfoundry.coding import CodingContext, PatchProposal
from agentfoundry.inference.ollama import OllamaClient
from agentfoundry.settings import Settings
from agentfoundry.workflow import invoke_workflow, read_workflow, run_workflow

PATCH = (
    "diff --git a/pricing.py b/pricing.py\n"
    "index 1111111..2222222 100644\n"
    "--- a/pricing.py\n"
    "+++ b/pricing.py\n"
    "@@ -1 +1,2 @@\n"
    "-return sum(prices)\n"
    "+total = sum(prices)\n"
    "+return total * 0.9 if total > 100 else total\n"
)
DEMO_CONTEXT = CodingContext(
    workspace_id="demo",
    workspace_name="Pricing Demo",
    workspace_identity="identity-demo",
    context_files=["pricing.py"],
    context_hashes={"pricing.py": "a" * 64},
    context_modes={"pricing.py": 0o644},
)


def _proposal(context: CodingContext = DEMO_CONTEXT) -> PatchProposal:
    return {
        **context,
        "patch": PATCH,
        "affected_files": ["pricing.py"],
        "base_hashes": {"pricing.py": "a" * 64},
        "base_modes": {"pricing.py": 0o644},
    }


@pytest.fixture
def saver() -> Iterator[InMemorySaver]:
    memory = InMemorySaver()
    with (
        patch.object(PostgresSaver, "from_conn_string") as connect,
        patch.object(memory, "setup", create=True),
    ):
        connect.return_value.__enter__.return_value = memory
        yield memory


@pytest.mark.usefixtures("saver")
def test_chat_keeps_full_transcript_and_supplies_prior_thread_messages() -> None:
    settings = Settings()
    with (
        patch("agentfoundry.workflow.route_request", return_value=("chat", 0.9)),
        patch.object(OllamaClient, "chat") as chat,
    ):
        for thread, text, previous in [
            ("a", "first", []),
            ("b", "other", []),
            ("a", "second", ["first", "reply to first"]),
            (
                "a",
                "third",
                ["first", "reply to first", "second", "reply to second"],
            ),
        ]:
            chat.return_value.message.content = f"reply to {text}"
            run_workflow(settings, thread, text, None)
            assert [m.content for m in chat.call_args.kwargs["history"]] == previous


@pytest.mark.usefixtures("saver")
def test_execution_rejection_skips_aider_and_clears_proposal() -> None:
    settings = Settings()
    with (
        patch("agentfoundry.workflow.route_request", return_value=("code", 0.9)) as route,
        patch("agentfoundry.workflow.inspect_coding_context", return_value=DEMO_CONTEXT),
        patch("agentfoundry.workflow.propose_patch") as propose,
        patch("agentfoundry.workflow.apply_patch") as apply,
    ):
        assert "--resume approve or --resume reject" in run_workflow(
            settings, "a", "Edit code", None
        )
        assert "rejected" in run_workflow(settings, "a", None, "reject")
        propose.assert_not_called()
        apply.assert_not_called()
        route.assert_called_once()
        with pytest.raises(ValueError, match="No approval"):
            run_workflow(settings, "a", None, "reject")


@pytest.mark.usefixtures("saver")
def test_web_coding_workflow_rejects_omitted_workspace_but_accepts_empty_context() -> None:
    settings = Settings()
    empty_context = CodingContext(
        workspace_id="workspace-alpha",
        workspace_name="Alpha Project",
        workspace_identity="identity-alpha",
        context_files=[],
        context_hashes={},
        context_modes={},
    )
    with (
        patch("agentfoundry.workflow.route_request", return_value=("code", 0.9)),
        patch(
            "agentfoundry.workflow.inspect_coding_context",
            return_value=empty_context,
        ) as inspect,
    ):
        with pytest.raises(ValueError, match="Select a Git workspace"):
            invoke_workflow(settings, "missing-workspace", "Create a file", None)
        result = invoke_workflow(
            settings,
            "empty-context",
            "Create a file",
            None,
            "workspace-alpha",
            [],
        )
    assert result["pending_action"] == "approve"
    inspect.assert_called_once_with("Create a file", settings, "workspace-alpha", [])


@pytest.mark.usefixtures("saver")
def test_proposal_persists_diff_and_apply_does_not_repeat_aider() -> None:
    settings = Settings()
    with (
        patch("agentfoundry.workflow.route_request", return_value=("code", 0.9)) as route,
        patch("agentfoundry.workflow.inspect_coding_context", return_value=DEMO_CONTEXT),
        patch("agentfoundry.workflow.propose_patch", return_value=_proposal()) as propose,
        patch("agentfoundry.workflow.apply_patch") as apply,
    ):
        run_workflow(settings, "a", "Edit pricing", None)
        review = run_workflow(settings, "a", None, "approve")
        assert "diff --git a/pricing.py" in review
        assert "resume apply or --resume reject" in review
        propose.assert_called_once()
        apply.assert_not_called()
        assert "applied" in run_workflow(settings, "a", None, "apply")
        apply.assert_called_once_with(
            PATCH,
            settings,
            workspace_id="demo",
            workspace_name="Pricing Demo",
            expected_identity="identity-demo",
            context_files=["pricing.py"],
            context_hashes={"pricing.py": "a" * 64},
            context_modes={"pricing.py": 0o644},
            affected_files=["pricing.py"],
            base_hashes={"pricing.py": "a" * 64},
            base_modes={"pricing.py": 0o644},
        )
        propose.assert_called_once()
        route.assert_called_once()
        with pytest.raises(ValueError, match="No approval"):
            run_workflow(settings, "a", None, "apply")


@pytest.mark.usefixtures("saver")
def test_review_rejection_discards_patch_without_applying() -> None:
    settings = Settings()
    with (
        patch("agentfoundry.workflow.route_request", return_value=("code", 0.9)),
        patch("agentfoundry.workflow.inspect_coding_context", return_value=DEMO_CONTEXT),
        patch("agentfoundry.workflow.propose_patch", return_value=_proposal()),
        patch("agentfoundry.workflow.apply_patch") as apply,
    ):
        run_workflow(settings, "a", "Edit pricing", None)
        run_workflow(settings, "a", None, "approve")
        assert "rejected" in run_workflow(settings, "a", None, "reject")
        apply.assert_not_called()


@pytest.mark.usefixtures("saver")
def test_rag_route_uses_existing_answer_function_and_records_citations() -> None:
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

    with (
        patch("agentfoundry.workflow.route_request", return_value=("rag", 0.9)),
        patch(
            "agentfoundry.workflow.create_qdrant_client",
            return_value=cast(QdrantClient, FakeQdrant()),
        ),
        patch("agentfoundry.workflow.OllamaClient", FakeOllama),
        patch(
            "agentfoundry.workflow.ask_with_citations",
            return_value=("The access code is MOSS-7429.", ["[1] sample.pdf, page 2"]),
        ),
    ):
        result = run_workflow(Settings(), "rag", "What is the code in the PDF?", None)
    assert "MOSS-7429" in result
    assert "sample.pdf, page 2" in result


@pytest.mark.usefixtures("saver")
def test_chat_drops_history_that_exceeds_context_budget() -> None:
    settings = Settings(ollama_context_tokens=256, ollama_max_generation_tokens=64)
    with (
        patch("agentfoundry.workflow.route_request", return_value=("chat", 0.9)),
        patch.object(OllamaClient, "chat") as chat,
    ):
        chat.return_value.message.content = "x" * 100
        run_workflow(settings, "bounded", "q", None)
        chat.return_value.message.content = "answer"
        run_workflow(settings, "bounded", "q2", None)
    assert chat.call_args.kwargs["history"] == []


@pytest.mark.usefixtures("saver")
def test_read_workflow_returns_persisted_state_and_empty_for_new_thread() -> None:
    settings = Settings()
    assert read_workflow(settings, "not-created") is None
    with (
        patch("agentfoundry.workflow.route_request", return_value=("code", 0.9)),
        patch("agentfoundry.workflow.inspect_coding_context", return_value=DEMO_CONTEXT),
        patch("agentfoundry.workflow.propose_patch") as propose,
    ):
        run_workflow(settings, "pending", "Edit pricing", None)
        pending = read_workflow(settings, "pending")
    propose.assert_not_called()
    assert pending is not None
    assert pending["pending_action"] == "approve"
    assert pending["values"]["request"] == "Edit pricing"


@pytest.mark.usefixtures("saver")
def test_workspace_identity_survives_approval_and_browser_workspace_switch() -> None:
    settings = Settings()
    alpha = CodingContext(
        workspace_id="workspace-alpha",
        workspace_name="Alpha Project",
        workspace_identity="identity-alpha",
        context_files=["src/alpha.py", "src/shared.py"],
        context_hashes={"src/alpha.py": "a" * 64, "src/shared.py": "b" * 64},
        context_modes={"src/alpha.py": 0o644, "src/shared.py": 0o644},
    )
    with (
        patch("agentfoundry.workflow.route_request", return_value=("code", 0.9)) as route,
        patch("agentfoundry.workflow.inspect_coding_context", return_value=alpha),
        patch("agentfoundry.workflow.propose_patch", return_value=_proposal(alpha)) as propose,
        patch("agentfoundry.workflow.apply_patch") as apply,
    ):
        execution = invoke_workflow(
            settings,
            "workspace-switch",
            "Change two files",
            None,
            "workspace-alpha",
            ["src/alpha.py", "src/shared.py"],
        )
        assert execution["pending_action"] == "approve"
        assert execution["values"].get("workspace_id") == "workspace-alpha"
        assert execution["values"].get("workspace_name") == "Alpha Project"

        # Resume carries only an action; a newly selected browser workspace is not an input.
        review = invoke_workflow(settings, "workspace-switch", None, "approve")
        assert review["pending_action"] == "apply"
        assert review["values"].get("workspace_id") == "workspace-alpha"
        assert review["values"].get("affected_files") == ["pricing.py"]
        assert propose.call_args.args[2] == "workspace-alpha"
        assert propose.call_args.args[3] == ["src/alpha.py", "src/shared.py"]

        applied = invoke_workflow(settings, "workspace-switch", None, "apply")
        assert applied["values"].get("workspace_id") == "workspace-alpha"
        apply.assert_called_once()
        route.assert_called_once()


def test_invalid_workflow_arguments() -> None:
    for args in (["--run", "hello"], ["--resume", "other", "--thread-id", "a"]):
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 2
