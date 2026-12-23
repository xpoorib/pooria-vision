# POORIA Vision

Official computer vision framework for [POORIA](https://github.com/xpoorib/pooria-language) — backed by **OpenCV 5.x**, **NumPy**, **ONNX Runtime**, and optional offline **RapidOCR** (PP-OCR ONNX), integrated with the real POORIA compiler and C11 virtual machine.

> **Status:** v0.1.0 (pre-1.0 MVP). All core image processing, segmentation, feature/optical-flow tracking, video I/O, camera calibration, perspective correction, ArUco/AprilTag markers, QR/barcode scanning, offline OCR, privacy-first face detection, and offline ONNX Runtime inference are implemented and tested against real inputs — zero fake AI results.

## Highlights

- **Native POORIA integration** — `pooria-vision` links the pinned unmodified `pooria-language` compiler/VM (`b52ee819d0db11346a1edef8ec707cb721896152`) with `runtime/pv_bridge.c` and embeds all 10 Vision modules (`Vision`, `Image`, `Filter`, `Segment`, `Feature`, `VisionCam`, `Geometry`, `Scan`, `Detect`, `Integrate`).
- **Privacy-first by default** — Camera and image processing stay **100% local**. Network URLs (`http://`, `https://`, `rtsp://`, `rtmp://`, `ftp://`) are blocked at both the C11 runtime and backend boundaries unless explicit consent is granted (`Vision.set_privacy_mode(false, true)`).
- **Face detection without identity recognition** — `Detect.faces` returns bounding boxes (and 5-point landmarks with YuNet ONNX) only. Identity recognition is disabled by default and raises a catchable `"privacy"` error if requested.
- **Persistent zero-socket IPC** — Pixels live in memory inside a persistent worker behind generation-checked integer handles over anonymous OS pipes (no TCP/HTTP servers). A C11 backend vtable (`runtime/pv_backend.h`) documents direct C++ `libopencv`/`libonnxruntime` linkage for embedded builds.
- **CPU default + optional GPU acceleration** — Execution device selection (`cpu`, `auto`, `cuda`, `opencl`, `directml`, `coreml`, `openvino`, `rocm`) transparently reports available providers and falls back honestly to CPU when unavailable.
- **No fabricated AI results** — Missing ONNX models fail explicitly; hand contour heuristics declare `ml_landmarks: false`; pose tracking without a `.task` model returns `available: false`.

## Quick start

### Requirements

- GCC or Clang (`std=c11`), `make` (or CMake 3.16+)
- Python 3.9+ with OpenCV, NumPy, and ONNX Runtime:

```sh
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
# Optional: QR generation, offline OCR (RapidOCR ONNX), and test fixtures
.venv/bin/pip install -r backend/requirements-full.txt
.venv/bin/pip install --no-deps rapidocr-onnxruntime
```

### Build & run

```sh
make                         # fetches pinned pooria-language & builds ./pooria-vision
make test                    # generates fixtures, runs backend tests, checks modules, runs POORIA tests & examples
make bench                   # runs reproducible CPU micro-benchmarks
```

### Minimal POORIA example

```pooria
use Vision.
use Image.
use Filter.
use Segment.

let img as ImageHandle be Image.load("tests/fixtures/scene.png").
let gray as ImageHandle be Image.convert_color(img, "bgr2gray").
let blurred as ImageHandle be Filter.gaussian_blur(gray, 5, 1.2).
let edges as ImageHandle be Filter.canny(blurred, 50.0, 150.0).
let otsu as Map[Any, Any] be Segment.otsu(gray, false).

print("Otsu threshold: " + to_text(otsu["threshold"])).
Image.save(edges, "edges.png").
Image.release_all().
```

Run it:

```sh
./pooria-vision run my_pipeline.por
```

## Capabilities

| Area | Module | Implementation |
|---|---|---|
| Runtime, GPU providers, privacy guard | `Vision` | C11 bridge + local anonymous-pipe worker |
| Image I/O, resize, crop, rotate, flip, pad, color convert, split/merge, blend, draw, stats, histogram, PSNR/SSIM | `Image` | OpenCV + NumPy |
| Blur, Gaussian, median, bilateral, custom convolution, sharpen, emboss, morphology, Sobel, Scharr, Laplacian, Canny, auto-Canny | `Filter` | OpenCV |
| Threshold, Otsu, adaptive threshold, HSV/range mask, connected components, contours, k-means, GrabCut, Watershed | `Segment` | OpenCV |
| ORB/SIFT/FAST/Shi-Tomasi (AKAZE/BRISK when available), BF/FLANN matching, RANSAC homography, sparse LK & dense Farneback optical flow, MOG2/KNN background subtraction, motion detect, template match, CSRT/KCF/MIL trackers, multi-object IoU tracker | `Feature` | OpenCV + Python IoU tracker |
| Camera & video capture, video writer, device listing, chessboard calibration, save/load JSON, undistort, `solvePnP`, `projectPoints` | `VisionCam` | OpenCV |
| Perspective/affine warps, 4-point rectification, document quad detection, ArUco/AprilTag marker generation, detection & pose (`SOLVEPNP_IPPE_SQUARE`) | `Geometry` | OpenCV ArUco + `solvePnP` |
| QR decode/generate, barcode decode, offline OCR | `Scan` | OpenCV QR/Barcode + `qrcode` + RapidOCR ONNX (Apache-2.0 PP-OCR) |
| Face detection (no identity by default), object detection (ONNX/YOLO/HOG person), hand gesture heuristic / MediaPipe tasks, pose landmarks, generic ONNX inference | `Detect` | OpenCV Haar/HOG/FaceDetectorYN + ONNX Runtime + optional MediaPipe |
| Ecosystem adapters | `Integrate` | POORIA AI, Mobile (`camera.capture`), Game (`Rect`/RGBA PNG), XR (`pooria.xr.pose.v1`) |

## Examples

- [`examples/image_processing/`](examples/image_processing/) — load, resize, crop, grayscale, blur, sharpen, custom convolution, Sobel, Canny, Otsu, k-means, PSNR/SSIM.
- [`examples/document_scanner/`](examples/document_scanner/) — automatic quad detection, 4-point perspective rectification, adaptive threshold, QR decode, offline RapidOCR ONNX.
- [`examples/gesture_tracking/`](examples/gesture_tracking/) — convexity-defect hand gesture analysis (labeled non-ML), sparse Lucas-Kanade optical flow, motion detection.
- [`examples/object_detection/`](examples/object_detection/) — privacy-first face detection, offline ONNX Runtime detection, multi-object IoU tracking, POORIA AI/Mobile/XR adapters.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [API Reference](docs/API.md)
- [Pretrained Models, Accuracy & Limitations](docs/MODELS.md)
- [Privacy & Local-Only Processing](docs/PRIVACY.md)
- [CPU & GPU Acceleration](docs/GPU_ACCELERATION.md)
- [POORIA Ecosystem Integration](docs/ECOSYSTEM.md)
- [Benchmarks](benchmarks/README.md)
- [Releasing](docs/RELEASING.md)
- [Security Policy](SECURITY.md)
- [Third-Party Notices](THIRD_PARTY_NOTICES.md)

## Known limitations

- **OpenCV 5.1.0 wheel**: `AKAZE_create` and `BRISK_create` are absent in the PyPI `opencv-contrib-python-headless` 5.1.0 wheel; use `orb`, `sift`, `fast`, or `shi_tomasi`. Feature availability is reported live via `Vision.status()["features"]`.
- **Pretrained ML models**: No large model weights are committed to Git. Haar cascades, HOG person detector, and RapidOCR PP-OCR models are provided by their respective packages. Optional MIT-licensed YuNet face detection and MediaPipe `.task` bundles can be supplied locally.
- **No live webcam / GPU hardware in CI**: Camera device enumeration and open error paths are tested, while video file capture/writing and CPU execution are tested end-to-end. GPU providers are verified through runtime provider discovery.
- **Direct C++ backend**: The default runtime uses a persistent local anonymous-pipe worker. `runtime/pv_backend.h` defines the C vtable for direct C++ `libopencv`/`libonnxruntime` builds when needed.

## License

MIT License — see [`LICENSE`](LICENSE). Third-party libraries retain their own licenses (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
