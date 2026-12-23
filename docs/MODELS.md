# Pretrained Models, Accuracy & Limitations

POORIA Vision never commits large model weights to Git and never fabricates detections. Every supported model source is listed below with its license, expected accuracy characteristics, and limitations.

## Bundled via open-source packages (offline)

| Model | Source / Package | License | Task | Accuracy & Limitations |
|---|---|---|---|---|
| Haar Cascade (`frontalface_default`, `frontalface_alt2`, `profileface`) | OpenCV | Intel/BSD | Anonymous face detection | Fast & offline with zero downloads. Good on well-lit frontal faces; lower recall on side profiles, heavy occlusion, or small faces. Higher false-positive rate than modern CNN detectors. No identity recognition. |
| HOG + Linear SVM People Detector | OpenCV | Apache 2.0 | Full-body pedestrian detection | Works offline for upright full-body people at medium/large scale. Struggles with partial occlusion, seated poses, and crowds. |
| PP-OCR ONNX (RapidOCR) | `rapidocr-onnxruntime` (optional) | Apache 2.0 | Printed text detection & recognition | Strong accuracy on clean printed documents and receipts (verified offline on synthetic fixtures; note thin sans-serif glyphs like `O`/`0` and tight spacing can merge words). Lower accuracy on handwriting, heavily skewed text, or low-contrast scenes. |

## User-supplied or optional downloaded models

| Model | License | Task | Notes |
|---|---|---|---|
| OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`) | MIT | Face detection + 5 landmarks | Downloadable via `scripts/fetch-models.py yunet` (not fetched in restricted offline sandboxes). Much higher accuracy & recall across poses/lighting than Haar cascades, still **no identity recognition**. |
| YOLOv5 / YOLOv8 / YOLOv11 / SSD `.onnx` | User-chosen (verify model license, e.g. Apache 2.0 / AGPL-3.0) | Object detection | Pass via `Detect.objects(img, {"method": "onnx", "model_path": "...", "labels": [...]})`. Supports `(N, 6)` `[x1, y1, x2, y2, score, class_id]` and `(4+C, N)` / `(N, 4+C)` layouts with NMS. Accuracy depends entirely on the supplied checkpoint and domain. |
| MediaPipe `hand_landmarker.task` / `pose_landmarker_*.task` | Apache 2.0 | 21-point hand / 33-point body landmarks | Optional; requires `pip install mediapipe` plus local `.task` bundle. Without a model file, `Detect.pose` returns `available: false` and `Detect.hands` explicitly reports `method: "contour_convexity_heuristic"` (`ml_landmarks: false`). |

## Synthetic test model (`tests/fixtures/tiny_det.onnx`)

`scripts/generate_fixtures.py` builds a 372-byte valid ONNX graph (`tiny_det.onnx`) solely to verify real `onnxruntime` session creation, tensor preprocessing, input-dependent execution, NMS postprocessing, and output decoding in CI without external downloads. **It is NOT a real object detector.**
