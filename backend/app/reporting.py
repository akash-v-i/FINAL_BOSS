from __future__ import annotations

import json
from pathlib import Path

from app.schemas import JobView


def write_json_report(job: JobView, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(json.loads(job.model_dump_json()), indent=2))
    return destination


def build_ledger(jobs: list[JobView], chain: dict[str, dict] | None = None) -> list["LedgerEntry"]:
    """Provenance ledger: one row per scan, with the parent link for
    sanitized copies and a trust score (1 - risk) for downstream consumers."""
    from app.schemas import LedgerEntry, ModuleStatus

    entries = []
    for job in jobs:
        risk = job.result.risk if job.result else None
        flagged = (
            sorted(name for name, score in risk.module_scores.items() if score >= 0.5) if risk else []
        )
        entries.append(
            LedgerEntry(
                job_id=job.id,
                parent_job_id=job.parent_job_id,
                file=job.source_name,
                sha256=job.sha256,
                created_at=job.created_at,
                status=job.status,
                decision=risk.decision if risk else None,
                risk_level=risk.risk_level if risk else None,
                risk_score=risk.risk_score if risk else None,
                trust_score=round(1 - risk.risk_score, 4) if risk else None,
                flagged_modules=flagged,
                seq=(chain or {}).get(job.id, {}).get("seq"),
                prev_hash=(chain or {}).get(job.id, {}).get("prev_hash"),
                entry_hash=(chain or {}).get(job.id, {}).get("entry_hash"),
            )
        )
    return entries


def _cell(value: str) -> str:
    """Spreadsheets run cells that start like a formula; a leading quote stops that."""
    return "'" + value if value.startswith(("=", "+", "-", "@", "\t", "\r")) else value


def ledger_to_csv(entries: list["LedgerEntry"]) -> str:
    import csv
    import io

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["job_id", "parent_job_id", "file", "sha256", "created_at", "status", "decision",
         "risk_level", "risk_score", "trust_score", "flagged_modules", "seq", "prev_hash", "entry_hash"]
    )
    for e in entries:
        writer.writerow(
            [e.job_id, e.parent_job_id or "", _cell(e.file), e.sha256, e.created_at.isoformat(), e.status.value,
             e.decision.value if e.decision else "", e.risk_level.value if e.risk_level else "",
             "" if e.risk_score is None else e.risk_score, "" if e.trust_score is None else e.trust_score,
             ";".join(e.flagged_modules), "" if e.seq is None else e.seq, e.prev_hash or "", e.entry_hash or ""]
        )
    return buffer.getvalue()
