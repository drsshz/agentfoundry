from __future__ import annotations

import signal
from collections.abc import Generator
from types import FrameType

import pytest
from _pytest.nodes import Item

_MODEL_TEST_DEADLINE_SECONDS = 150


def _raise_model_test_timeout(_signum: int, _frame: FrameType | None) -> None:
    raise TimeoutError(
        f"Model integration test exceeded {_MODEL_TEST_DEADLINE_SECONDS} seconds"
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: Item) -> Generator[None]:
    if item.get_closest_marker("model_integration") is None:
        yield
        return

    previous_handler = signal.signal(signal.SIGALRM, _raise_model_test_timeout)
    previous_timer = signal.setitimer(
        signal.ITIMER_REAL,
        _MODEL_TEST_DEADLINE_SECONDS,
    )
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)
