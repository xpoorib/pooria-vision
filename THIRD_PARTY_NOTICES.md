# Third-Party Notices

POORIA Vision first-party code is licensed under the MIT License (`LICENSE`). It builds on or integrates with the following open-source projects:

| Component | License | Usage |
|---|---|---|
| [pooria-language](https://github.com/xpoorib/pooria-language) | Owner's upstream terms (pinned at `b52ee819d0db11346a1edef8ec707cb721896152`; fetched at build time, not vendored) | Compiler, bytecode verifier, VM, and standard library |
| [OpenCV](https://github.com/opencv/opencv) (`opencv-contrib-python-headless`) | Apache License 2.0 | Image processing, video I/O, calibration, ArUco, QR/barcode, Haar cascades, HOG detector |
| [NumPy](https://numpy.org/) | BSD 3-Clause | N-dimensional array storage and linear algebra |
| [ONNX Runtime](https://onnxruntime.ai/) | MIT License | Offline ML inference (CPU + optional GPU execution providers) |
| [RapidOCR](https://github.com/RapidAI/RapidOCR) (`rapidocr-onnxruntime`, optional) | Apache License 2.0 | Offline PP-OCR ONNX text detection and recognition models |
| [qrcode](https://github.com/lincolnloop/python-qrcode) (optional) | BSD License | QR code image generation |
| [ONNX](https://github.com/onnx/onnx) (optional/test) | Apache License 2.0 | Generating deterministic test graph (`tiny_det.onnx`) |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) (optional) | Apache License 2.0 | Optional hand/pose landmark tracking when user supplies `.task` models |
| [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo) (optional download) | MIT License | Optional DNN face detector (`face_detection_yunet_2023mar.onnx`, not bundled in Git) |

Note: Haar cascade XML files shipped inside OpenCV are under the Intel/BSD license (see OpenCV's bundled license notices).
