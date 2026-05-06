#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local SQLite persistence for PhotoRAG sessions, followups and feedback."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "photorrag_app.sqlite3"


class SQLiteStore:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or os.getenv("PHOTORAG_SQLITE_PATH") or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    input_type TEXT NOT NULL,
                    user_input TEXT NOT NULL,
                    image_path TEXT NOT NULL DEFAULT '',
                    scene_type TEXT NOT NULL DEFAULT '',
                    evidence_count INTEGER NOT NULL DEFAULT 0,
                    self_check_passed INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS followups (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    route TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    comment TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_created_at
                    ON sessions(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_followups_session_id
                    ON followups(session_id);
                CREATE INDEX IF NOT EXISTS idx_feedback_session_id
                    ON feedback(session_id);
                """
            )

    def save_session(
        self,
        *,
        input_type: str,
        user_input: str,
        image_path: str,
        result: dict[str, Any],
    ) -> str:
        session_id = uuid.uuid4().hex
        now = _utc_now()
        scene = result.get("scene") or {}
        self_check = result.get("self_check") or {}
        evidences = result.get("evidences") or []
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, input_type, user_input, image_path, scene_type,
                    evidence_count, self_check_passed, result_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    input_type,
                    user_input,
                    image_path,
                    str(scene.get("scene_type") or ""),
                    len(evidences),
                    1 if self_check.get("passed") else 0,
                    json.dumps(result, ensure_ascii=False),
                    now,
                    now,
                ),
            )
        return session_id

    def save_followup(self, *, session_id: str, question: str, response: dict[str, Any]) -> str:
        followup_id = uuid.uuid4().hex
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO followups (id, session_id, question, response_json, route, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    followup_id,
                    session_id,
                    question,
                    json.dumps(response, ensure_ascii=False),
                    str(response.get("route") or ""),
                    now,
                ),
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        return followup_id

    def save_feedback(self, *, session_id: str, rating: int, comment: str = "") -> str:
        feedback_id = uuid.uuid4().hex
        with self._connect() as conn:
            exists = conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if exists is None:
                raise KeyError(f"session_id 不存在：{session_id}")
            conn.execute(
                """
                INSERT INTO feedback (id, session_id, rating, comment, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (feedback_id, session_id, int(rating), comment, _utc_now()),
            )
        return feedback_id

    def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.id, s.input_type, s.user_input, s.image_path, s.scene_type,
                    s.evidence_count, s.self_check_passed, s.created_at, s.updated_at,
                    COUNT(f.id) AS feedback_count,
                    AVG(f.rating) AS average_rating
                FROM sessions s
                LEFT JOIN feedback f ON f.session_id = s.id
                GROUP BY s.id
                ORDER BY s.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        data = _row_to_dict(row)
        data["result"] = json.loads(data.pop("result_json"))
        return data

    def list_followups(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM followups WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
        items = [_row_to_dict(row) for row in rows]
        for item in items:
            item["response"] = json.loads(item.pop("response_json"))
        return items

    def list_feedback(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def session_detail(self, session_id: str) -> dict[str, Any] | None:
        session = self.get_session(session_id)
        if session is None:
            return None
        return {
            "session": session,
            "followups": self.list_followups(session_id),
            "feedback": self.list_feedback(session_id),
        }

    def delete_session(self, session_id: str) -> bool:
        """Delete one session and its local followups/feedback records."""

        with self._connect() as conn:
            exists = conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if exists is None:
                return False
            conn.execute("DELETE FROM feedback WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM followups WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return True

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
