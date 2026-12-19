import sys

from loguru import logger

from agentfoundry.settings import Settings


def configure_logging(settings: Settings) -> None:
    logger.remove()

    logger.add(
        sys.stderr,
        level=settings.log_level,
        serialize=settings.log_json,
        colorize=False,
        backtrace=False,
        diagnose=False,
    )