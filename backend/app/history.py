from __future__ import annotations

import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.computer_vision import PROJECT_ROOT


def database_path() -> Path:
    configured = os.getenv("LOCAL_AI_DATABASE_PATH")
    path = Path(configured).expanduser() if configured else Path("data/analyses.sqlite3")
    return path if path.is_absolute() else PROJECT_ROOT / path


class AnalysisHistory:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or database_path()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute(
            """CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                processing_time_ms REAL NOT NULL,
                result_json TEXT NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS analysis_questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
            )"""
        )
        return connection

    def save(self, result: dict[str, Any]) -> dict[str, Any]:
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO analyses (id, created_at, processing_time_ms, result_json) "
                "VALUES (?, ?, ?, ?)",
                (
                    result["id"],
                    created_at,
                    result["processing_time_ms"],
                    json.dumps(result, separators=(",", ":")),
                ),
            )
        return {"created_at": created_at, **result}

    def get(self, analysis_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT created_at, result_json FROM analyses WHERE id = ?",
                (analysis_id,),
            ).fetchone()
        if row is None:
            return None
        return {"created_at": row["created_at"], **json.loads(row["result_json"])}

    def list(self, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
        with self._connect() as connection:
            total = connection.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            rows = connection.execute(
                "SELECT created_at, result_json FROM analyses "
                "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return ([{"created_at": row["created_at"], **json.loads(row["result_json"])} for row in rows], total)

    def metrics(self) -> dict[str, int | float | None]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total, AVG(processing_time_ms) AS average, "
                "MAX(processing_time_ms) AS maximum FROM analyses"
            ).fetchone()
        return {
            "total_analyses": row["total"],
            "average_processing_time_ms": row["average"],
            "max_processing_time_ms": row["maximum"],
        }

    def save_question(
        self,
        analysis_id: str,
        question: str,
        answer: str,
    ) -> dict[str, Any]:
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO analysis_questions (analysis_id, created_at, question, answer) "
                "VALUES (?, ?, ?, ?)",
                (analysis_id, created_at, question, answer),
            )
            question_id = cursor.lastrowid
        return {
            "id": question_id,
            "analysis_id": analysis_id,
            "created_at": created_at,
            "question": question,
            "answer": answer,
        }

    def list_questions(self, analysis_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, analysis_id, created_at, question, answer "
                "FROM analysis_questions WHERE analysis_id = ? ORDER BY id",
                (analysis_id,),
            ).fetchall()
        return [dict(row) for row in rows]
