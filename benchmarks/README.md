# Benchmarks

Run the reproducible benchmark suite locally:

```sh
make bench
# or:
python3 scripts/run-benchmarks.py
```

## Measured results (reference sandbox)

Measured directly on **Linux 6.1.158+ x86_64**, **Python 3.11.2**, **OpenCV 5.1.0**, **ONNX Runtime 1.32.0**, CPU execution provider (`CPUExecutionProvider`):

| Operation | Median (ms) | Mean (ms) | Est. ops/s | Iterations |
|---|---:|---:|---:|---:|
| `image.convert_color (bgr2gray)` | 0.12 | 0.13 | 8,203.8 | 50 |
| `image.resize (640x480->320x240)` | 0.25 | 0.26 | 3,932.4 | 50 |
| `segment.otsu (640x480)` | 0.30 | 0.30 | 3,358.1 | 40 |
| `filter.canny (50, 150)` | 0.47 | 0.50 | 2,113.3 | 40 |
| `filter.gaussian_blur (k=5)` | 0.49 | 0.53 | 2,046.4 | 50 |
| `filter.sobel (magnitude)` | 0.90 | 0.95 | 1,111.9 | 40 |
| `geometry.detect_markers (4x4_50)` | 1.02 | 1.04 | 981.3 | 25 |
| `geometry.detect_document_quad` | 1.68 | 1.75 | 594.3 | 25 |
| `feature.optical_flow_sparse` | 7.13 | 7.06 | 140.2 | 20 |
| `feature.detect (ORB 500)` | 9.14 | 9.20 | 109.4 | 25 |
| `scan.qr_decode` | 9.14 | 9.30 | 109.4 | 20 |
| `feature.match (ORB)` | 18.08 | 18.35 | 55.3 | 15 |
| `detect.faces (Haar frontal)` | 122.88 | 125.28 | 8.1 | 10 |
| `inference.run (tiny_det.onnx)` | 0.10 | 0.11 | 10,295.3 | 50 |

## Methodology notes

- Each measurement performs 1 warm-up call, then measures wall-clock latency across `n` iterations inside a warm persistent backend session.
- End-to-end POORIA CLI calls add one-time worker startup (~150–250 ms) plus tiny per-call JSON-RPC pipe overhead (typically <0.1 ms).
- `tiny_det.onnx` is a minimal 3-node ONNX Runtime sanity graph (NOT a real object detector); real YOLOv8/YOLOv11/YuNet models run significantly slower on CPU and benefit from GPU execution providers where installed.
- Machine-dependent numbers are reported strictly as measured observations, not cross-framework claims.
