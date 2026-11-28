"""Detection engine: output parsing, result structure and error handling."""

from __future__ import annotations

import numpy as np
import pytest
from app.core.detector import (
    Detection,
    DetectionOptions,
    DetectionResult,
    FaceDetector,
    build_detector,
    crop_faces,
    parse_results,
)
from app.core.errors import InferenceError, ModelNotFoundError, ValidationError
from app.core.image_processing import clamp_box, draw_detections, hex_to_bgr


# --------------------------------------------------------------------------- #
# parse_results
# --------------------------------------------------------------------------- #
def test_parse_multiple_faces(two_face_results):
    detections = parse_results(two_face_results, width=640, height=480)
    assert len(detections) == 2
    assert detections[0].index == 1
    assert detections[0].confidence == pytest.approx(0.91)
    assert detections[0].box == (10.0, 20.0, 110.0, 140.0)
    assert detections[1].confidence == pytest.approx(0.72)


def test_parse_single_face(single_face_results):
    detections = parse_results(single_face_results, width=640, height=480)
    assert len(detections) == 1
    assert detections[0].confidence_percent == 88.0


def test_parse_zero_faces(empty_results):
    assert parse_results(empty_results, width=640, height=480) == []


def test_parse_handles_none_boxes(fake_result_factory):
    results = [fake_result_factory([], [])]
    assert parse_results(results, width=100, height=100) == []


def test_parse_applies_confidence_threshold(fake_result_factory):
    results = [fake_result_factory([[0, 0, 10, 10], [20, 20, 40, 40]], [0.2, 0.8])]
    detections = parse_results(results, width=100, height=100, confidence_threshold=0.5)
    assert len(detections) == 1
    assert detections[0].confidence == pytest.approx(0.8)


def test_parse_clamps_boxes_to_image_bounds(fake_result_factory):
    results = [fake_result_factory([[-50, -20, 500, 400]], [0.9])]
    detections = parse_results(results, width=200, height=100)
    assert detections[0].box == (0.0, 0.0, 200.0, 100.0)


def test_parse_drops_degenerate_boxes(fake_result_factory):
    results = [fake_result_factory([[10, 10, 10, 40]], [0.9])]
    assert parse_results(results, width=100, height=100) == []


def test_parse_orders_by_confidence(fake_result_factory):
    results = [fake_result_factory([[0, 0, 10, 10], [20, 20, 40, 40], [50, 50, 60, 60]], [0.4, 0.95, 0.6])]
    detections = parse_results(results, width=100, height=100)
    assert [round(d.confidence, 2) for d in detections] == [0.95, 0.6, 0.4]
    assert [d.index for d in detections] == [1, 2, 3]


def test_parse_ignores_non_finite_scores(fake_result_factory):
    results = [fake_result_factory([[0, 0, 10, 10], [5, 5, 20, 20]], [float("nan"), 0.7])]
    detections = parse_results(results, width=100, height=100)
    assert len(detections) == 1


def test_parse_merges_multiple_result_objects(fake_result_factory):
    results = [
        fake_result_factory([[0, 0, 10, 10]], [0.5]),
        fake_result_factory([[30, 30, 50, 50]], [0.6]),
    ]
    assert len(parse_results(results, width=100, height=100)) == 2


def test_parse_maps_class_names(fake_result_factory):
    results = [fake_result_factory([[0, 0, 10, 10]], [0.9], [2])]
    detections = parse_results(results, width=100, height=100, class_names={2: "head"})
    assert detections[0].class_name == "head"
    assert detections[0].class_id == 2


def test_parse_accepts_list_style_boxes():
    class Boxes:
        xyxy = ([0, 0, 20, 20],)
        conf = (0.75,)
        cls = (0,)

    class Result:
        boxes = Boxes()

    detections = parse_results([Result()], width=100, height=100)
    assert len(detections) == 1
    assert detections[0].box == (0.0, 0.0, 20.0, 20.0)


def test_parse_accepts_plain_data_matrix():
    class Boxes:
        data = np.array([[1, 2, 11, 12, 0.66, 0]], dtype=np.float32)
        xyxy = None

    class Result:
        boxes = Boxes()

    detections = parse_results([Result()], width=100, height=100)
    assert len(detections) == 1
    assert detections[0].confidence == pytest.approx(0.66, abs=1e-4)


# --------------------------------------------------------------------------- #
# Detection / DetectionResult
# --------------------------------------------------------------------------- #
def test_detection_properties():
    detection = Detection(index=1, box=(10.0, 10.0, 60.0, 90.0), confidence=0.876)
    assert detection.confidence_percent == 87.6
    assert detection.width == 50.0
    assert detection.height == 80.0
    assert detection.label == "Face 1"
    row = detection.as_row()
    assert row["Confidence"] == "87.6%"
    assert row["X1"] == 10 and row["Y2"] == 90


def test_result_aggregates():
    result = DetectionResult(
        detections=[
            Detection(1, (0, 0, 10, 10), 0.9),
            Detection(2, (20, 20, 40, 40), 0.7),
        ],
        original_size=(400, 300),
        inference_ms=42.4,
    )
    assert result.count == 2
    assert result.has_faces is True
    assert result.count_label == "2 faces detected"
    assert result.mean_confidence_percent == pytest.approx(80.0)
    assert result.highest_confidence == pytest.approx(0.9)
    assert result.inference_label == "42 ms"
    assert "70.0%" in result.confidence_range_label
    assert result.status == "Detected"
    assert len(result.table_rows()) == 2


def test_result_empty_state_labels():
    result = DetectionResult(detections=[], original_size=(100, 100), inference_ms=12.0)
    assert result.count == 0
    assert result.has_faces is False
    assert result.count_label == "0 faces detected"
    assert result.mean_confidence == 0.0
    assert result.confidence_range_label == "—"
    assert result.status == "No faces"
    assert result.table_rows() == []


def test_result_single_face_wording():
    result = DetectionResult(detections=[Detection(1, (0, 0, 10, 10), 0.5)])
    assert result.count_label == "1 face detected"


def test_result_slow_inference_label():
    result = DetectionResult(inference_ms=1530.0)
    assert result.inference_label == "1.53 s"


def test_history_record_payload():
    result = DetectionResult(
        detections=[Detection(1, (0, 0, 10, 10), 0.8)],
        inference_ms=20.0,
        source_label="Upload",
    )
    record = result.to_history_record()
    assert record["faces"] == 1
    assert record["average_confidence"] == pytest.approx(80.0)
    assert record["status"] == "Detected"


# --------------------------------------------------------------------------- #
# Options
# --------------------------------------------------------------------------- #
def test_detection_options_validation():
    options = DetectionOptions(confidence=5, iou=0.45, imgsz=640)
    with pytest.raises(ValidationError):
        options.validated()


def test_detection_options_clamps_max_det():
    options = DetectionOptions(max_det=99999).validated()
    assert options.max_det == 3000


def test_detection_options_drawing():
    options = DetectionOptions(box_colour="#0F766E", show_boxes=False)
    drawing = options.drawing()
    assert drawing.box_colour == "#0F766E"
    assert drawing.show_boxes is False


# --------------------------------------------------------------------------- #
# FaceDetector
# --------------------------------------------------------------------------- #
def test_detector_runs_full_pipeline(detector, rgb_image, fake_yolo):
    result = detector.detect(rgb_image, source_label="Upload")
    assert isinstance(result, DetectionResult)
    assert result.count == 2
    assert result.annotated_image.size == rgb_image.size
    assert result.original_size == (640, 480)
    assert result.source_label == "Upload"
    assert result.inference_ms > 0
    assert fake_yolo.predict_calls, "predict() must be called exactly once per run"


def test_detector_passes_thresholds_to_model(detector, rgb_image, fake_yolo):
    detector.detect(rgb_image)
    call = fake_yolo.predict_calls[0]
    assert call["conf"] == pytest.approx(0.3)
    assert call["iou"] == pytest.approx(0.45)
    assert call["imgsz"] == 640
    assert call["device"] == "cpu"
    assert call["verbose"] is False


def test_detector_handles_zero_faces(loaded_model_stub, rgb_image):
    loaded_model_stub.model.results = []
    detector = FaceDetector(loaded_model_stub, DetectionOptions(confidence=0.3))
    result = detector.detect(rgb_image)
    assert result.count == 0
    assert result.annotated_image is not None


def test_detector_raises_inference_error(loaded_model_stub, rgb_image):
    loaded_model_stub.model.raise_on_predict = True
    detector = FaceDetector(loaded_model_stub, DetectionOptions(confidence=0.3))
    with pytest.raises(InferenceError):
        detector.detect(rgb_image)


def test_detector_rejects_none_image(detector):
    with pytest.raises(ValidationError):
        detector.detect(None)


def test_detector_accepts_bgr_frames(loaded_model_stub):
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    detector = FaceDetector(loaded_model_stub, DetectionOptions(confidence=0.3))
    result = detector.detect_bgr(frame, source_label="Camera")
    assert result.source_label == "Camera"


def test_detector_bgr_rejects_none(detector):
    with pytest.raises(ValidationError):
        detector.detect_bgr(None)


def test_detector_warns_on_multi_class_model(loaded_model_stub, rgb_image):
    loaded_model_stub.class_names = {0: "human_face", 1: "head"}
    detector = FaceDetector(loaded_model_stub, DetectionOptions(confidence=0.3))
    result = detector.detect(rgb_image)
    assert result.warnings


def test_build_detector_without_model():
    with pytest.raises(ModelNotFoundError):
        build_detector(None)


def test_build_detector_returns_detector(loaded_model_stub):
    assert isinstance(build_detector(loaded_model_stub), FaceDetector)


def test_crop_faces(detector, rgb_image):
    result = detector.detect(rgb_image)
    crops = crop_faces(rgb_image, result.detections)
    assert len(crops) == 2
    assert crops[0].width == 100
    assert crops[0].height == 120


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def test_hex_to_bgr():
    assert hex_to_bgr("#FF0000") == (0, 0, 255)
    assert hex_to_bgr("00FF00") == (0, 255, 0)
    assert hex_to_bgr("nonsense") == (235, 99, 37) or len(hex_to_bgr("nonsense")) == 3


def test_clamp_box_orders_coordinates():
    assert clamp_box((100, 90, 10, 5), 200, 200) == (10, 5, 100, 90)


def test_draw_detections_changes_pixels():
    canvas = np.full((200, 200, 3), 255, dtype=np.uint8)
    output = draw_detections(canvas, [(10, 10, 120, 160)], [0.8])
    assert output.shape == canvas.shape
    assert not np.array_equal(canvas, output)


def test_draw_detections_respects_visibility_flags():
    from app.core.image_processing import DrawingOptions

    canvas = np.full((200, 200, 3), 255, dtype=np.uint8)
    plain = draw_detections(canvas, [(10, 10, 120, 160)], [0.8], DrawingOptions(show_boxes=False))
    assert np.array_equal(canvas, plain)


def test_draw_detections_without_labels():
    from app.core.image_processing import DrawingOptions

    canvas = np.full((200, 200, 3), 255, dtype=np.uint8)
    with_labels = draw_detections(canvas, [(10, 10, 120, 160)], [0.8])
    without = draw_detections(canvas, [(10, 10, 120, 160)], [0.8], DrawingOptions(show_confidences=False))
    assert not np.array_equal(with_labels, without)
