"""Small durable conversation transcript store, separate from model context."""

from typing import Any

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from agentfoundry.settings import Settings
from agentfoundry.storage.postgres import connection_options


def _connect(settings: Settings) -> psycopg.Connection[Any]:
    return psycopg.connect(make_conninfo("", **connection_options(settings)))


def initialize(settings: Settings) -> None:
    with _connect(settings) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS agentfoundry_conversations (
                thread_id text PRIMARY KEY,
                title text NOT NULL,
                workspace_id text,
                document_ids jsonb NOT NULL DEFAULT '[]'::jsonb,
                messages jsonb NOT NULL DEFAULT '[]'::jsonb,
                created_at timestamptz NOT NULL DEFAULT now(),
                updated_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )


def get(settings: Settings, thread_id: str) -> dict[str, object] | None:
    initialize(settings)
    with _connect(settings) as connection:
        row = connection.execute(
            """SELECT thread_id, title, workspace_id, document_ids, messages,
                      created_at, updated_at
               FROM agentfoundry_conversations WHERE thread_id = %s""",
            (thread_id,),
        ).fetchone()
    if row is None:
        return None
    keys = (
        "thread_id", "title", "workspace_id", "document_ids", "messages",
        "created_at", "updated_at",
    )
    return dict(zip(keys, row, strict=True))


def save(
    settings: Settings,
    thread_id: str,
    messages: list[dict[str, object]],
    *,
    workspace_id: str | None = None,
    document_ids: list[str] | None = None,
) -> None:
    first_user = next(
        (
            str(message.get("content", "")).strip()
            for message in messages
            if message.get("role") == "user" and message.get("content")
        ),
        "New conversation",
    )
    title = first_user.replace("\n", " ")[:96] or "New conversation"
    with _connect(settings) as connection:
        connection.execute(
            """
            INSERT INTO agentfoundry_conversations
                (thread_id, title, workspace_id, document_ids, messages)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (thread_id) DO UPDATE SET
                workspace_id = EXCLUDED.workspace_id,
                document_ids = EXCLUDED.document_ids,
                messages = EXCLUDED.messages,
                updated_at = now()
            """,
            (
                thread_id,
                title,
                workspace_id,
                Jsonb(document_ids or []),
                Jsonb(messages),
            ),
        )


def list_all(settings: Settings) -> list[dict[str, object]]:
    initialize(settings)
    with _connect(settings) as connection:
        rows = connection.execute(
            """SELECT thread_id, title, workspace_id, document_ids,
                      jsonb_array_length(messages), created_at, updated_at
               FROM agentfoundry_conversations
               WHERE jsonb_array_length(messages) > 0
               ORDER BY updated_at DESC"""
        ).fetchall()
    return [
        {
            "thread_id": row[0],
            "title": row[1],
            "workspace_id": row[2],
            "document_ids": row[3],
            "message_count": row[4],
            "created_at": row[5],
            "updated_at": row[6],
        }
        for row in rows
    ]


def checkpoint_thread_ids(settings: Settings) -> list[str]:
    with _connect(settings) as connection:
        exists = connection.execute(
            "SELECT to_regclass('public.checkpoints')"
        ).fetchone()
        if not exists or exists[0] is None:
            return []
        return [row[0] for row in connection.execute(
            "SELECT DISTINCT thread_id FROM checkpoints"
        ).fetchall()]
