from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from app.schemas import AnalysisResult, JobStatus, JobView, MediaType


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


class JobNotFoundError(LookupError):
    pass


GENESIS_HASH = "0" * 64


def _entry_hash(prev_hash: str, event: str, job_id: str, payload_json: str, created_at: str) -> str:
    """Hash of one ledger entry, covering the previous entry's hash. Changing,
    removing or reordering any earlier entry changes every hash after it."""
    body = json.dumps(
        {"prev": prev_hash, "event": event, "job": job_id, "payload": payload_json, "at": created_at},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(body.encode()).hexdigest()


class JobRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialise(self) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    error TEXT,
                    result_json TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON analysis_jobs(created_at DESC)"
            )
            # Append-only, hash-chained provenance ledger. Rows are only ever
            # inserted: deleting a scan appends a "deleted" event, it does not
            # remove the record that the scan happened.
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS ledger_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    note TEXT NOT NULL,
                    text_sample TEXT NOT NULL,
                    gateway_decision TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            # Chat messages that were refused or marked suspicious. Clean
            # messages are never stored here.
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_incidents (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    prompt_score REAL NOT NULL,
                    reasons TEXT NOT NULL,
                    attachments TEXT NOT NULL
                )
                """
            )
            # Lightweight forward migration: databases created before the
            # provenance link existed just gain the (nullable) column.
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(analysis_jobs)")}
            if "parent_job_id" not in columns:
                connection.execute("ALTER TABLE analysis_jobs ADD COLUMN parent_job_id TEXT")

    def create(
        self,
        *,
        job_id: str,
        source_name: str,
        source_path: Path,
        media_type: MediaType,
        sha256: str,
        size_bytes: int,
        parent_job_id: str | None = None,
    ) -> JobView:
        now = _utc_iso()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO analysis_jobs (
                    id, status, source_name, source_path, media_type, sha256,
                    size_bytes, created_at, updated_at, parent_job_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    JobStatus.QUEUED,
                    source_name,
                    str(source_path),
                    media_type,
                    sha256,
                    size_bytes,
                    now,
                    now,
                    parent_job_id,
                ),
            )
        return self.get(job_id)

    def get(self, job_id: str) -> JobView:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise JobNotFoundError(job_id)
        return self._to_view(row)

    def source_path(self, job_id: str) -> Path:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT source_path FROM analysis_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise JobNotFoundError(job_id)
        return Path(row["source_path"])

    def find_latest_completed_by_sha256(self, sha256: str) -> JobView | None:
        """Look up a previously completed analysis of byte-identical content.
        Lets the API skip re-running every detector on a duplicate upload --
        a real efficiency win for a gateway that may see the same image
        submitted repeatedly (retries, the same asset reused across
        requests)."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM analysis_jobs
                WHERE sha256 = ? AND status = ? AND result_json IS NOT NULL
                ORDER BY created_at DESC LIMIT 1
                """,
                (sha256, JobStatus.COMPLETED),
            ).fetchone()
        return self._to_view(row) if row is not None else None

    def list(self, limit: int = 50) -> list[JobView]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM analysis_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._to_view(row) for row in rows]

    def delete(self, job_id: str) -> None:
        with self._connection() as connection:
            row = connection.execute("SELECT source_name, sha256 FROM analysis_jobs WHERE id = ?", (job_id,)).fetchone()
            cursor = connection.execute("DELETE FROM analysis_jobs WHERE id = ?", (job_id,))
            if cursor.rowcount == 0:
                raise JobNotFoundError(job_id)
            self._append_ledger(connection, job_id, "deleted", {"file": row["source_name"], "sha256": row["sha256"]})

    # ---------------------------------------------------------- chat incidents

    def add_chat_incident(self, *, incident_id: str, user_id: str, status: str, prompt: str, prompt_score: float, reasons: list[str], attachments: list[dict]) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO chat_incidents (id, user_id, created_at, status, prompt, prompt_score, reasons, attachments) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (incident_id, user_id, _utc_iso(), status, prompt, prompt_score, json.dumps(reasons), json.dumps(attachments)),
            )
            self._append_ledger(connection, incident_id, "chat_" + status, {"user": user_id, "files": len(attachments)})

    def list_chat_incidents(self, limit: int = 100) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute("SELECT * FROM chat_incidents ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(row), "reasons": json.loads(row["reasons"]), "attachments": json.loads(row["attachments"])} for row in rows]

    # ---------------------------------------------------------------- feedback

    def add_feedback(self, job_id: str, verdict: str, note: str, text_sample: str, gateway_decision: str | None) -> int:
        """Record a human correction. The text the OCR read is kept with it so
        the text classifier can be retrained without keeping the image."""
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO feedback (job_id, verdict, note, text_sample, gateway_decision, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (job_id, verdict, note, text_sample[:4000], gateway_decision, _utc_iso()),
            )
            self._append_ledger(connection, job_id, "feedback", {"verdict": verdict, "gateway_decision": gateway_decision})
            return int(cursor.lastrowid)

    def list_feedback(self, limit: int = 200) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute("SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------ ledger

    @staticmethod
    def _append_ledger(connection: sqlite3.Connection, job_id: str, event: str, payload: dict) -> None:
        last = connection.execute("SELECT entry_hash FROM ledger_events ORDER BY seq DESC LIMIT 1").fetchone()
        prev_hash = last["entry_hash"] if last else GENESIS_HASH
        created_at = _utc_iso()
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        connection.execute(
            "INSERT INTO ledger_events (job_id, event, payload, created_at, prev_hash, entry_hash) VALUES (?, ?, ?, ?, ?, ?)",
            (job_id, event, payload_json, created_at, prev_hash, _entry_hash(prev_hash, event, job_id, payload_json, created_at)),
        )

    def ledger_chain(self, limit: int = 500) -> list[dict]:
        """Newest first."""
        with self._connection() as connection:
            rows = connection.execute("SELECT * FROM ledger_events ORDER BY seq DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]

    def verify_ledger(self) -> dict:
        """Recompute the whole chain from the stored entries. Reports the first
        entry that does not match, or the head hash if everything does. Note the
        limit of any hash chain: removing the newest entries leaves a shorter
        chain that still verifies, so record the head hash somewhere else if
        that matters."""
        with self._connection() as connection:
            rows = connection.execute("SELECT * FROM ledger_events ORDER BY seq ASC").fetchall()
        expected_prev = GENESIS_HASH
        for row in rows:
            if row["prev_hash"] != expected_prev:
                return {"valid": False, "entries": len(rows), "head_hash": None, "broken_at_seq": row["seq"], "reason": "An earlier entry was removed or changed"}
            recomputed = _entry_hash(row["prev_hash"], row["event"], row["job_id"], row["payload"], row["created_at"])
            if recomputed != row["entry_hash"]:
                return {"valid": False, "entries": len(rows), "head_hash": None, "broken_at_seq": row["seq"], "reason": "This entry's contents do not match its hash"}
            expected_prev = row["entry_hash"]
        return {"valid": True, "entries": len(rows), "head_hash": expected_prev if rows else None, "broken_at_seq": None, "reason": None}

    def set_status(self, job_id: str, status: JobStatus) -> None:
        self._update(job_id, status=status)

    def complete(self, job_id: str, result: AnalysisResult, *, partial: bool = False) -> None:
        status = JobStatus.PARTIAL if partial else JobStatus.COMPLETED
        self._update(job_id, status=status, result_json=result.model_dump_json())
        risk = result.risk
        with self._connection() as connection:
            row = connection.execute("SELECT source_name, sha256, parent_job_id FROM analysis_jobs WHERE id = ?", (job_id,)).fetchone()
            self._append_ledger(
                connection,
                job_id,
                "scanned",
                {
                    "file": row["source_name"],
                    "sha256": row["sha256"],
                    "parent_job_id": row["parent_job_id"],
                    "decision": risk.decision.value,
                    "risk_level": risk.risk_level.value,
                    "risk_score": risk.risk_score,
                    "flagged_modules": sorted(n for n, v in risk.module_scores.items() if v >= 0.5),
                },
            )

    def fail(self, job_id: str, error: str) -> None:
        self._update(job_id, status=JobStatus.FAILED, error=error[:1000])
        with self._connection() as connection:
            row = connection.execute("SELECT source_name, sha256 FROM analysis_jobs WHERE id = ?", (job_id,)).fetchone()
            self._append_ledger(connection, job_id, "failed", {"file": row["source_name"], "sha256": row["sha256"], "error": error[:200]})

    def _update(
        self,
        job_id: str,
        *,
        status: JobStatus,
        result_json: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE analysis_jobs
                SET status = ?, result_json = COALESCE(?, result_json),
                    error = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, result_json, error, _utc_iso(), job_id),
            )
            if cursor.rowcount == 0:
                raise JobNotFoundError(job_id)

    @staticmethod
    def _to_view(row: sqlite3.Row) -> JobView:
        result_data = json.loads(row["result_json"]) if row["result_json"] else None
        return JobView(
            id=row["id"],
            status=JobStatus(row["status"]),
            source_name=row["source_name"],
            media_type=MediaType(row["media_type"]),
            sha256=row["sha256"],
            size_bytes=row["size_bytes"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            error=row["error"],
            parent_job_id=row["parent_job_id"],
            result=AnalysisResult.model_validate(result_data) if result_data else None,
        )
