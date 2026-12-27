"""Local SQLite project library for separated stems and mixer/loop presets (SRS FR-5.2)."""

from __future__ import annotations

import json
import sqlite3
import threading
import weakref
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
        self._lock = threading.RLock()
        self._conn = self._open_connection()
        self._finalizer = weakref.finalize(self, self._close_conn, self._conn)
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    @staticmethod
    def _close_conn(conn: sqlite3.Connection) -> None:
        try:
            conn.close()
        except Exception:
            pass

    def close(self) -> None:
        """Close the persistent SQLite connection cleanly."""
        with self._lock:
            if self._finalizer.alive:
                self._finalizer()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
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
            self._conn.commit()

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
        with self._lock:
            cur = self._conn.execute(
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
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM projects WHERE id = ?", (cur.lastrowid,)).fetchone()
        assert row is not None
        return self._row_to_record(row)

    def list_projects(self) -> list[ProjectRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM projects ORDER BY id DESC").fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_project(self, project_id: int) -> Optional[ProjectRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def update_state(
        self,
        project_id: int,
        mixer_state: Optional[dict[str, Any]] = None,
        loop_state: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            if mixer_state is not None:
                self._conn.execute(
                    "UPDATE projects SET mixer_state_json = ? WHERE id = ?",
                    (json.dumps(mixer_state), project_id),
                )
            if loop_state is not None:
                self._conn.execute(
                    "UPDATE projects SET loop_state_json = ? WHERE id = ?",
                    (json.dumps(loop_state), project_id),
                )
            self._conn.commit()

    def delete_project(self, project_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            self._conn.commit()
            return cur.rowcount > 0
