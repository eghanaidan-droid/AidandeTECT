# Delivery report

Verification performed on the delivered code base.

**Environment used for verification**

| Component | Version |
| --- | --- |
| Python | 3.13.18 |
| Streamlit | 1.67.0 |
| Ultralytics | 8.4.218 |
| PyTorch | 2.15.0+cpu |
| OpenCV | 5.1.0 (headless) |
| Pillow | 13.0.0 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| Pytest | 8.x |
| Ruff | 0.17.6 |

The supported range is documented as Python 3.10+ and the pinned
`requirements*.txt` constraints; the versions above are simply what the
verification run used.

---

## 1. Automated tests

```
$ python -m pytest
193 passed in 10.48s
```

No test is currently skipped on the verification machine. On machines without
PyTorch installed, tests that need it (`test_detect_device_cuda_falls_back_without_gpu`)
skip themselves cleanly instead of failing.

Coverage (`python -m pytest --cov=app`): **85 % overall**, with the core engine
well covered:

| Module | Coverage |
| --- | --- |
| `app/core/detector.py` | 95 % |
| `app/core/history.py` | 97 % |
| `app/core/image_processing.py` | 96 % |
| `app/core/validation.py` | 91 % |
| `app/core/model_loader.py` | 90 % |
| `app/core/config.py` | 72 % |
| `app/ui/theme.py` | 96 % |
| `app/ui/state.py` | 88 % |
| `app/ui/workflow.py` | 74 % |
| `app/views/*` | rendered end-to-end by `tests/test_workflow_and_views.py` |

Requirement-to-test mapping:

| Requirement | Test(s) |
| --- | --- |
| Missing model behaviour | `test_missing_model_reports_missing`, `test_load_model_raises_when_missing`, `test_cache_returns_none_and_records_error_when_missing`, `test_detection_page_explains_missing_model` |
| Invalid model handling | `test_empty_file_is_invalid`, `test_garbage_file_is_invalid`, `test_oversized_file_is_rejected`, `test_load_model_rejects_incompatible_weights`, `test_load_model_rejects_non_detection_task` |
| Model-loading logic | `test_load_model_success`, `test_load_model_handles_list_class_names`, `test_load_model_reports_missing_ultralytics`, `test_load_model_falls_back_to_cpu_when_move_fails` |
| Caching / reload | `test_cache_loads_once_and_reuses`, `test_cache_invalidates_when_file_changes`, `test_cache_reload_forces_new_instance`, `test_get_model_cache_is_process_wide_singleton` |
| Device selection | `test_detect_device_cpu_is_forced`, `test_detect_device_auto_returns_known_device`, `test_list_devices_includes_cpu_and_auto` |
| Image validation | 40+ cases in `tests/test_validation.py` (PNG/JPEG/WebP, extension mismatch, MIME mismatch, corruption, truncation, empty, oversize, EXIF rotation, greyscale, RGBA, tiny images) |
| Image preprocessing | `test_pil_bgr_roundtrip`, `test_resize_for_display_*`, `test_to_rgb_array_shape`, `test_exif_orientation_is_applied` |
| Detection output parsing | `parse_results` suite (multi/single/zero, thresholds, clamping, ordering, non-finite scores, list-style and `data`-matrix outputs) |
| Bounding box handling | `test_parse_clamps_boxes_to_image_bounds`, `test_parse_drops_degenerate_boxes`, `test_clamp_box_orders_coordinates`, `test_box_iou*`, `test_scale_box` |
| Confidence threshold validation | `test_valid_confidence_values`, `test_invalid_confidence_values`, `test_non_numeric_confidence`, `test_invalid_iou_values` |
| Session history | `test_add_and_order_newest_first`, `test_history_limit_trimming`, `test_clear_history`, `test_add_from_result`, `test_history_stats*` |
| Export functionality | `test_csv_export_headers_and_rows`, `test_json_export_structure`, `test_export_is_utf8_safe`, `test_export_filename_extension` |
| Application startup | `test_app_starts_without_model`, `test_navigation_reaches_every_page`, `test_settings_page_renders_model_controls`, `test_history_page_empty_state` |
| Navigation / interface | `test_navigation_targets_match_views`, `test_session_defaults`, `test_navigation_updates_page`, `test_ui_copy_avoids_academic_sections`, `test_application_does_not_render_tracebacks` |
| Error handling | `test_detector_raises_inference_error`, `test_detector_rejects_none_image`, `test_corrupted_file` |
| Workflow + recording | `test_run_detection_records_history`, `test_run_detection_without_model_returns_message`, `test_run_detection_handles_inference_failure` |
| View rendering | `test_each_view_renders_without_exceptions` (all five views), `test_home_view_has_working_cta`, `test_settings_view_exposes_advanced_expander`, `test_detection_view_disables_detection_without_model` |

All inference inside the test suite is **mocked** (`FakeYOLO`, `FakeResult`,
`FakeBoxes` in `tests/conftest.py`). No mocked output is ever rendered to a real
user: the mocks live only in `tests/`.

## 2. Linting and formatting

```
$ python -m ruff check .
All checks passed!

$ python -m ruff format --check .
37 files already formatted
```

## 3. Manual functional verification (real browser)

The application was started with `python -m streamlit run app/main.py`,
inspected with a headless Chromium browser at 1440×1200 and at 420×900
(responsive check), and driven through the main flows.

Verified:

- **Home** renders branding, product description, model status chip, primary
  CTA, feature list, model card, session card, privacy notice.
- **Sidebar navigation** reaches all five pages; the active page is highlighted.
- **Image detection (no model)**: professional "Detection model not installed"
  notice with expected path and "Detection disabled" chip; **Detect faces** is
  genuinely disabled (`is_disabled() == True`); upload and preview still work.
- **Image detection (invalid upload)**: `broken.png` (non-image bytes) produced
  *"The file is not a readable image or is corrupted."* and no traceback.
- **Image detection (with a model present)**: upload → preview → run detection →
  original/annotated comparison, summary metrics, download buttons, per-face
  table, face-crop gallery and run details all rendered; a run was recorded in
  history with status, timing and face count.
- **Camera** page exposes *Still capture* and *Live detection* tabs, clearly
  labelled; camera permission UI is Streamlit's native prompt.
- **History**: empty state with entry points; populated table, aggregate
  metrics, export buttons and confirmation-guarded clear.
- **Settings**: sliders, toggles, colour picker with live SVG annotation
  preview, collapsible *Advanced settings* (IoU, inference size, device),
  Save/Reset, model card with Check/Reload/Unload, limits reference.
- **Error surfacing**: pressing *Reload model* with no weights shows the
  user-facing message, not a stack trace.
- **Privacy/technical copy**: no dataset, training-graph, confusion-matrix or
  assignment language anywhere in the interface (asserted by a test).

## 4. What was verified with a real model runtime

PyTorch (CPU build) and Ultralytics were installed in the verification
environment, and the full pipeline was exercised without any mocked component:

1. `app.core.model_loader.load_model()` loaded a genuine Ultralytics `detect`
   checkpoint, resolved the CPU device, read class names and measured load time.
2. `app.core.detector.FaceDetector.detect()` executed real
   `model.predict(...)` inference on a real image, timed it, parsed the real
   result tensors and produced an annotated image and a history record.
3. With the real (randomly initialised) checkpoint, the model returned **zero**
   detections for the test photo — the UI reported *"0 faces detected"* and the
   "No faces found in this image" explanation. Nothing was fabricated.

The throwaway checkpoint used for that pipeline check was **deleted** afterwards;
no `.pt` file ships with this project.

## 5. Still requires the trained model

Everything below depends on weights that only you can supply:

- Detection accuracy on your edge cases (occlusion, small faces, low light).
- Real confidence values, face counts and inference timings in your environment.
- Choosing the production inference size and confidence threshold.
- GPU timings (CUDA/MPS), which need hardware this verification did not have.

To activate: copy your trained weights to `models/best.pt`, then
**Settings → Reload model** (or restart the app). No code changes are needed.

## 6. Known limitations

- *Live detection* re-runs the Streamlit script per frame, so the frame rate is
  limited (typically 1–3 fps depending on hardware). Still capture is the
  reliable path and is presented first.
- `opencv-python-headless` is used by default (no GUI window); if you need
  `cv2.imshow`, install `opencv-python` instead.
- History is session-scoped by design, so it disappears when the browser session
  ends (export first if you need the records).
- Images larger than the configured limits are rejected rather than silently
  downscaled, to keep resource use predictable.
