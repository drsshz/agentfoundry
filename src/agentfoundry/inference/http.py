from __future__ import annotations

import asyncio
from collections.abc import Mapping

import httpx


async def request_json(
    base_url: str,
    method: str,
    path: str,
    payload: Mapping[str, object] | None,
    *,
    timeout_seconds: float,
    connect_timeout_seconds: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> object:
    """Make one request with a hard wall-clock deadline, including body reads."""
    timeout = httpx.Timeout(
        timeout_seconds,
        connect=min(connect_timeout_seconds, timeout_seconds),
    )
    async with asyncio.timeout(timeout_seconds):
        async with httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
        ) as client:
            response = await client.request(method, path, json=payload)
            response.raise_for_status()
            if method == "GET" and not response.content:
                return {}
            return response.json()
