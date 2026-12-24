"""Local SQLite project library for separated stems and mixer/loop presets (SRS FR-5.2)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class ProjectRecord:
    """Stored metadata for a separated track project."""

    id: int
    title: str
    source_path: str
    stem_dir: str
    preset_key: str
    duration_seconds: float
    bpm: Optional[float]
    musical_key: Optional[str]
    mixer_state: dict[str, Any]
    loop_state: dict[str, Any]
    created_at: str


class ProjectLibrary:
    """SQLite-backed local library storing tracks, metadata, and practice presets."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    stem_dir TEXT NOT NULL,
                    preset_key TEXT NOT NULL,
                    duration_seconds REAL NOT NULL DEFAULT 0.0,
                    bpm REAL,
                    musical_key TEXT,
                    mixer_state_json TEXT NOT NULL DEFAULT '{}',
                    loop_state_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ProjectRecord:
        return ProjectRecord(
            id=int(row["id"]),
            title=str(row["title"]),
            source_path=str(row["source_path"]),
            stem_dir=str(row["stem_dir"]),
            preset_key=str(row["preset_key"]),
            duration_seconds=float(row["duration_seconds"]),
            bpm=float(row["bpm"]) if row["bpm"] is not None else None,
            musical_key=str(row["musical_key"]) if row["musical_key"] is not None else None,
            mixer_state=json.loads(row["mixer_state_json"] or "{}"),
            loop_state=json.loads(row["loop_state_json"] or "{}"),
            created_at=str(row["created_at"]),
        )

    def save_project(
        self,
        title: str,
        source_path: str | Path,
        stem_dir: str | Path,
        preset_key: str,
        duration_seconds: float,
        bpm: Optional[float] = None,
        musical_key: Optional[str] = None,
        mixer_state: Optional[dict[str, Any]] = None,
        loop_state: Optional[dict[str, Any]] = None,
    ) -> ProjectRecord:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO projects (
                    title, source_path, stem_dir, preset_key, duration_seconds,
                    bpm, musical_key, mixer_state_json, loop_state_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    title,
                    str(source_path),
                    str(stem_dir),
                    preset_key,
                    float(duration_seconds),
                    bpm,
                    musical_key,
                    json.dumps(mixer_state or {}),
                    json.dumps(loop_state or {}),
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (cur.lastrowid,)).fetchone()
        assert row is not None
        return self._row_to_record(row)

    def list_projects(self) -> list[ProjectRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY id DESC").fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_project(self, project_id: int) -> Optional[ProjectRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def update_state(
        self,
        project_id: int,
        mixer_state: Optional[dict[str, Any]] = None,
        loop_state: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._connect() as conn:
            if mixer_state is not None:
                conn.execute(
                    "UPDATE projects SET mixer_state_json = ? WHERE id = ?",
                    (json.dumps(mixer_state), project_id),
                )
            if loop_state is not None:
                conn.execute(
                    "UPDATE projects SET loop_state_json = ? WHERE id = ?",
                    (json.dumps(loop_state), project_id),
                )
            conn.commit()

    def delete_project(self, project_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            conn.commit()
            return cur.rowcount > 0
