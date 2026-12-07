"""Prediction persistence with SQLAlchemy when available and sqlite3 as fallback."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DATABASE_URL = os.getenv("CREDENCE_DATABASE_URL", "sqlite:///./data/credence.db")
_SQLALCHEMY = False

try:
    from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
    from sqlalchemy.orm import declarative_base, sessionmaker

    Base = declarative_base()

    class PredictionLog(Base):
        __tablename__ = "prediction_logs"
        id = Column(Integer, primary_key=True)
        default_probability = Column(Float, nullable=False)
        predicted_default = Column(Integer, nullable=False)
        model_version = Column(String(64), nullable=True)
        created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
        input_json = Column(String, nullable=True)

    _SQLALCHEMY = True
except ImportError:
    class PredictionLog:
        """Minimal record type used by the sqlite3 fallback."""
        pass


def _sqlite_path() -> Path:
    value = DATABASE_URL
    if value.startswith("sqlite:///"):
        value = value[len("sqlite:///"):]
    path = Path(value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def init_db() -> None:
    if _SQLALCHEMY:
        if DATABASE_URL.startswith("sqlite:///"):
            path = _sqlite_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            engine = create_engine(f"sqlite:///{path.as_posix()}", connect_args={"check_same_thread": False})
        else:
            engine = create_engine(DATABASE_URL)
        Base.metadata.create_all(engine)
        return
    path = _sqlite_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                default_probability REAL NOT NULL,
                predicted_default INTEGER NOT NULL,
                model_version TEXT,
                created_at TEXT NOT NULL,
                input_json TEXT
            )"""
        )


def log_prediction(probability: float, predicted_default: bool, model_version: str | None,
                   input_data: dict | None = None) -> None:
    init_db()
    created = datetime.now(timezone.utc)
    if _SQLALCHEMY:
        path = _sqlite_path()
        engine = create_engine(f"sqlite:///{path.as_posix()}", connect_args={"check_same_thread": False})
        factory = sessionmaker(bind=engine)
        with factory() as session:
            session.add(PredictionLog(
                default_probability=probability, predicted_default=int(predicted_default),
                model_version=model_version, created_at=created,
                input_json=json.dumps(input_data) if input_data is not None else None,
            ))
            session.commit()
        engine.dispose()
        return
    with sqlite3.connect(_sqlite_path()) as connection:
        connection.execute(
            "INSERT INTO prediction_logs (default_probability,predicted_default,model_version,created_at,input_json) VALUES (?,?,?,?,?)",
            (probability, int(predicted_default), model_version, created.isoformat(),
             json.dumps(input_data) if input_data is not None else None),
        )


def monitoring_snapshot() -> dict:
    init_db()
    with sqlite3.connect(_sqlite_path()) as connection:
        count = connection.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()[0]
        rows = connection.execute(
            "SELECT default_probability, created_at FROM prediction_logs ORDER BY id DESC LIMIT 1000"
        ).fetchall()
    probs = [float(row[0]) for row in rows]
    threshold = float(os.getenv("CREDENCE_THRESHOLD", 0.5))
    model_info_path = Path("reports") / "model_info.json"
    if model_info_path.exists():
        try:
            with model_info_path.open(encoding="utf-8") as file:
                threshold = float(json.load(file).get("decision_threshold", threshold))
        except (OSError, ValueError, TypeError):
            pass
    return {
        "available": True,
        "window_size": len(rows),
        "prediction_count": int(count),
        "mean_default_probability": sum(probs) / len(probs) if probs else None,
        "decision_threshold": threshold,
        "high_risk_share": sum(value >= threshold for value in probs) / len(probs) if probs else None,
        "latest_prediction_at": rows[0][1] if rows else None,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
