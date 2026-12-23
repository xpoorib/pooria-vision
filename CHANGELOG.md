# Changelog

All notable changes to POORIA Vision are documented in this file.

## [0.1.0] - 2026-12-23

### Added
- Native C11 POORIA runtime bridge (`runtime/pv_bridge.c`, `runtime/pv_backend.h`) linking unmodified pinned `pooria-language` (`b52ee819d0db11346a1edef8ec707cb721896152`) via `native_find=por_core_native_find` and `main=por_cli_main`.
- Ten embedded POORIA modules: `Vision`, `Image`, `Filter`, `Segment`, `Feature`, `VisionCam`, `Geometry`, `Scan`, `Detect`, and `Integrate`.
- Persistent zero-socket anonymous-pipe backend engine (`backend/pooria_vision_engine/`) powered by OpenCV 5.x, NumPy, ONNX Runtime, and optional RapidOCR ONNX.
- Privacy-first enforcement: local-only processing enabled by default in both C11 and backend; face identity recognition disabled by default with catchable `"privacy"` errors.
- Four runnable examples: `image_processing`, `document_scanner`, `gesture_tracking`, and `object_detection`.
- Automated backend unittest suite (`tests/test_backend.py`) and four POORIA end-to-end test suites (`tests/vision_*_test.por`).
- Reproducible CPU benchmark script (`scripts/run-benchmarks.py`) and measured results (`benchmarks/README.md`).
- GitHub Actions CI (`.github/workflows/ci.yml`) and tag-triggered release workflow (`.github/workflows/release.yml`).
- Full documentation suite under `docs/`, `SECURITY.md`, and `THIRD_PARTY_NOTICES.md`.
