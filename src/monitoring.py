"""Lightweight prediction logging and drift summaries."""
from __future__ import annotations

def monitoring_snapshot() -> dict:
    """Return the database layer's portable SQLite/SQLAlchemy monitoring summary."""
    from database.init_db import monitoring_snapshot as read_snapshot
    return read_snapshot()
