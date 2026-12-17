import json

import pytest
from loguru import logger

from agentfoundry.logging import configure_logging
from agentfoundry.settings import Settings


@pytest.mark.parametrize("log_json", [False, True])
def test_logging(
    capsys: pytest.CaptureFixture[str],
    log_json: bool,
) -> None:
    settings = Settings(
        _env_file=None,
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