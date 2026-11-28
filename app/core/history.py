"""Session-scoped detection history with CSV/JSON export.

History lives in ``st.session_state`` only: nothing is written to disk unless the
user explicitly downloads their own record. Photographs are never stored.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.core.config import settings

HISTORY_KEY = "detection_history"
COUNTER_KEY = "detection_counter"

CSV_COLUMNS = [
    "id",
    "timestamp",
    "source",
    "image_name",
    "faces_detected",
    "average_confidence",
    "inference_ms",
    "status",
    "confidence_threshold",
    "iou_threshold",
    "image_size",
]


@dataclass
class HistoryRecord:
    """One detection run."""

    id: int
    timestamp: str
    source: str
    image_name: str
    faces_detected: int
    average_confidence: float
    inference_ms: float
    status: str
    confidence_threshold: float = 0.0
    iou_threshold: float = 0.0
    image_size: str = ""
    device: str = ""
    model_name: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def display_time(self) -> str:
        try:
            stamp = datetime.fromisoformat(self.timestamp)
            return stamp.strftime("%d %b %Y · %H:%M:%S")
        except ValueError:  # pragma: no cover - defensive
            return self.timestamp

    @property
    def short_time(self) -> str:
        try:
            return datetime.fromisoformat(self.timestamp).strftime("%H:%M:%S")
        except ValueError:  # pragma: no cover
            return self.timestamp

    @property
    def faces_label(self) -> str:
        if self.faces_detected == 1:
            return "1 face"
        return f"{self.faces_detected} faces"

    @property
    def confidence_label(self) -> str:
        if self.faces_detected == 0:
            return "—"
        return f"{self.average_confidence:.1f}%"

    @property
    def inference_label(self) -> str:
        if self.inference_ms >= 1000:
            return f"{self.inference_ms / 1000:.2f} s"
        return f"{self.inference_ms:.0f} ms"

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("meta", None)
        return data

    def as_row(self) -> dict[str, Any]:
        return {
            "Time": self.display_time,
            "Source": self.source,
            "Image": self.image_name or "—",
            "Faces": self.faces_detected,
            "Avg. confidence": self.confidence_label,
            "Inference": self.inference_label,
            "Status": self.status,
        }


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def create_record(
    *,
    record_id: int,
    source: str,
    image_name: str,
    faces_detected: int,
    average_confidence: float,
    inference_ms: float,
    status: str = "Completed",
    confidence_threshold: float = 0.0,
    iou_threshold: float = 0.0,
    image_size: str = "",
    device: str = "",
    model_name: str = "",
    timestamp: str | None = None,
) -> HistoryRecord:
    """Build a history record with normalised, presentation-safe values."""
    return HistoryRecord(
        id=int(record_id),
        timestamp=timestamp or _now_iso(),
        source=source or "Unknown",
        image_name=image_name or "",
        faces_detected=max(0, int(faces_detected)),
        average_confidence=round(float(average_confidence), 1),
        inference_ms=round(float(inference_ms), 1),
        status=status or "Completed",
        confidence_threshold=round(float(confidence_threshold), 2),
        iou_threshold=round(float(iou_threshold), 2),
        image_size=image_size,
        device=device,
        model_name=model_name,
    )


def record_from_result(result: Any, *, record_id: int, image_name: str = "") -> HistoryRecord:
    """Create a record from a :class:`DetectionResult`-like object."""
    return create_record(
        record_id=record_id,
        source=result.source_label,
        image_name=image_name,
        faces_detected=result.count,
        average_confidence=result.mean_confidence_percent,
        inference_ms=result.inference_ms,
        status="Completed" if result.count else "No faces",
        confidence_threshold=result.confidence_threshold,
        iou_threshold=result.iou_threshold,
        image_size=f"{result.original_size[0]} × {result.original_size[1]}",
        device=result.device_label,
        model_name="best.pt",
    )


# --------------------------------------------------------------------------- #
# Session store helpers (Streamlit dependent, kept thin so tests can stub)
# --------------------------------------------------------------------------- #
def _session() -> Any:
    import streamlit as st

    return st.session_state


def get_history() -> list[HistoryRecord]:
    """Return the session history, newest first."""
    state = _session()
    history = state.get(HISTORY_KEY)
    if history is None:
        history = []
        state[HISTORY_KEY] = history
    return history


def next_record_id() -> int:
    state = _session()
    value = int(state.get(COUNTER_KEY, 0)) + 1
    state[COUNTER_KEY] = value
    return value


def add_record(record: HistoryRecord) -> HistoryRecord:
    """Append a record, trimming the oldest entries beyond the configured limit."""
    history = get_history()
    history.insert(0, record)
    if len(history) > settings.history_limit:
        del history[settings.history_limit :]
    return record


def add_from_result(result: Any, *, image_name: str = "") -> HistoryRecord:
    record = record_from_result(result, record_id=next_record_id(), image_name=image_name)
    return add_record(record)


def clear_history() -> None:
    state = _session()
    state[HISTORY_KEY] = []


def history_stats(history: Iterable[HistoryRecord] | None = None) -> dict[str, Any]:
    """Aggregate figures used at the top of the history screen."""
    records = list(history if history is not None else get_history())
    total = len(records)
    faces = sum(r.faces_detected for r in records)
    scored = [r for r in records if r.faces_detected > 0]
    avg_conf = round(sum(r.average_confidence for r in scored) / len(scored), 1) if scored else 0.0
    avg_ms = round(sum(r.inference_ms for r in records) / total, 1) if total else 0.0
    return {
        "total": total,
        "faces": faces,
        "average_confidence": avg_conf,
        "average_inference_ms": avg_ms,
    }


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def to_csv(history: Iterable[HistoryRecord]) -> str:
    """Serialise history as CSV text."""
    records = list(history)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for record in records:
        writer.writerow({column: getattr(record, column, "") for column in CSV_COLUMNS})
    return buffer.getvalue()


def to_json(history: Iterable[HistoryRecord]) -> str:
    """Serialise history as pretty-printed JSON text."""
    payload = {
        "application": settings.app_name,
        "version": settings.version,
        "exported_at": _now_iso(),
        "count": 0,
        "records": [],
    }
    records = list(history)
    payload["count"] = len(records)
    payload["records"] = [record.as_dict() for record in records]
    return json.dumps(payload, indent=2, ensure_ascii=False)


def export_filename(extension: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"detection-history-{stamp}.{extension.lstrip('.')}"


def iter_rows(history: Iterable[HistoryRecord]) -> Iterator[dict[str, Any]]:
    for record in history:
        yield record.as_row()
