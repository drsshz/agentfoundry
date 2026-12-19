import json
from pathlib import Path

import pytest
from loguru import logger

from agentfoundry.logging import configure_logging
from agentfoundry.settings import Settings


@pytest.mark.parametrize("log_json", [False, True])
def test_logging(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    log_json: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = Settings(
        log_level="INFO",
        log_json=log_json,
    )

    configure_logging(settings)

    try:
        logger.info("AgentFoundry started")

        captured = capsys.readouterr()

        assert "AgentFoundry started" in captured.err

        if log_json:
            payload = json.loads(captured.err)
            assert "record" in payload

    finally:
        logger.remove()
