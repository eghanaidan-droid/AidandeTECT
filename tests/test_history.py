"""Session history storage, statistics and export."""

from __future__ import annotations

import csv
import io
import json

import pytest
from app.core import history as history_module
from app.core.detector import Detection, DetectionResult
from app.core.history import (
    HISTORY_KEY,
    HistoryRecord,
    add_from_result,
    add_record,
    clear_history,
    create_record,
    export_filename,
    get_history,
    history_stats,
    next_record_id,
    record_from_result,
    to_csv,
    to_json,
)


def _record(**overrides) -> HistoryRecord:
    payload = {
        "record_id": 1,
        "source": "Upload",
        "image_name": "portrait.jpg",
        "faces_detected": 2,
        "average_confidence": 81.5,
        "inference_ms": 34.2,
        "status": "Completed",
        "confidence_threshold": 0.35,
        "iou_threshold": 0.45,
        "image_size": "1024 × 768",
    }
    payload.update(overrides)
    return create_record(**payload)


def test_create_record_defaults_and_rounding():
    record = create_record(
        record_id=7,
        source="Camera",
        image_name="capture.jpg",
        faces_detected=1,
        average_confidence=90.123,
        inference_ms=12.345,
    )
    assert record.id == 7
    assert record.average_confidence == 90.1
    assert record.inference_ms == 12.3
    assert record.timestamp


def test_create_record_normalises_negative_faces():
    record = _record(faces_detected=-3)
    assert record.faces_detected == 0


def test_display_helpers():
    record = _record()
    assert "·" in record.display_time
    assert record.faces_label == "2 faces"
    assert record.confidence_label == "81.5%"
    assert record.inference_label == "34 ms"
    assert _record(faces_detected=1).faces_label == "1 face"
    assert _record(faces_detected=0).confidence_label == "—"


def test_slow_inference_label():
    assert _record(inference_ms=2100).inference_label == "2.10 s"


def test_empty_history_on_first_access(fake_state):
    assert get_history() == []
    assert HISTORY_KEY in fake_state


def test_add_and_order_newest_first(fake_state):
    add_record(_record(record_id=1))
    add_record(_record(record_id=2, source="Camera"))
    records = get_history()
    assert [r.id for r in records] == [2, 1]


def test_history_limit_trimming(fake_state, monkeypatch):
    from app.core import config as config_module

    monkeypatch.setattr(config_module.settings, "history_limit", 3, raising=False)
    for index in range(6):
        add_record(_record(record_id=index))
    assert len(get_history()) == 3
    assert [r.id for r in get_history()] == [5, 4, 3]


def test_next_record_id_increments(fake_state):
    assert next_record_id() == 1
    assert next_record_id() == 2


def test_clear_history(fake_state):
    add_record(_record())
    clear_history()
    assert get_history() == []


def test_add_from_result(fake_state):
    result = DetectionResult(
        detections=[Detection(1, (0, 0, 10, 10), 0.9), Detection(2, (10, 10, 20, 20), 0.7)],
        original_size=(100, 100),
        inference_ms=25.0,
        source_label="Upload",
        confidence_threshold=0.35,
        iou_threshold=0.45,
        device_label="CPU",
    )
    record = add_from_result(result, image_name="group.jpg")
    assert record.id == 1
    assert record.faces_detected == 2
    assert record.average_confidence == pytest.approx(80.0)
    assert record.image_size == "100 × 100"
    assert get_history()[0] is record


def test_record_from_result_with_no_faces(fake_state):
    result = DetectionResult(detections=[], inference_ms=8.0, source_label="Camera")
    record = record_from_result(result, record_id=1)
    assert record.faces_detected == 0
    assert record.status == "No faces"


def test_record_from_detector_output(fake_state, detector, rgb_image):
    result = detector.detect(rgb_image)
    record = add_from_result(result, image_name="photo.jpg")
    assert record.faces_detected == result.count
    assert record.inference_ms > 0
    assert record.model_name == "best.pt"


def test_history_stats(fake_state):
    add_record(_record(record_id=1, faces_detected=2, average_confidence=80.0, inference_ms=20.0))
    add_record(_record(record_id=2, faces_detected=0, average_confidence=0.0, inference_ms=40.0))
    stats = history_stats()
    assert stats["total"] == 2
    assert stats["faces"] == 2
    assert stats["average_confidence"] == pytest.approx(80.0)
    assert stats["average_inference_ms"] == pytest.approx(30.0)


def test_history_stats_empty(fake_state):
    stats = history_stats([])
    assert stats == {"total": 0, "faces": 0, "average_confidence": 0.0, "average_inference_ms": 0.0}


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def test_csv_export_headers_and_rows():
    text = to_csv([_record(record_id=1), _record(record_id=2)])
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 2
    assert rows[0]["source"] == "Upload"
    assert rows[0]["faces_detected"] == "2"
    assert rows[1]["id"] == "2"
    assert set(rows[0]) == set(history_module.CSV_COLUMNS)


def test_csv_export_empty_history():
    rows = list(csv.DictReader(io.StringIO(to_csv([]))))
    assert rows == []


def test_json_export_structure():
    payload = json.loads(to_json([_record()]))
    assert payload["count"] == 1
    assert payload["version"]
    assert payload["records"][0]["image_name"] == "portrait.jpg"
    assert "meta" not in payload["records"][0]


def test_json_export_empty():
    payload = json.loads(to_json([]))
    assert payload["count"] == 0
    assert payload["records"] == []


def test_export_filename_extension():
    assert export_filename("csv").endswith(".csv")
    assert export_filename(".json").endswith(".json")


def test_export_is_utf8_safe():
    record = _record(image_name="portrait-é.jpg")
    assert "portrait-é.jpg" in to_csv([record])
    assert "portrait-é.jpg" in to_json([record])


def test_record_row_shape():
    row = _record().as_row()
    assert set(row) == {"Time", "Source", "Image", "Faces", "Avg. confidence", "Inference", "Status"}
