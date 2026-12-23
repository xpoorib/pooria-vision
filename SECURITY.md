# Security & Privacy Policy

## Local-first camera guarantee

POORIA Vision is designed to keep all camera frames, video streams, and images strictly **local by default**:

- **Zero network sockets in IPC:** The C11 bridge (`runtime/pv_bridge.c`) communicates with the OpenCV/ONNX worker exclusively over anonymous OS pipes (`pipe()`), never TCP/HTTP/WebSockets.
- **URL blocking by default:** `local_only` defaults to `true` (`POORIA_VISION_LOCAL_ONLY=1`). Passing `http://`, `https://`, `rtsp://`, `rtmp://`, or `ftp://` sources is rejected with a catchable `"privacy"` error at **both** the C11 bridge and Python backend boundaries unless the application explicitly calls `Vision.set_privacy_mode(false, true)`.
- **No automatic telemetry or uploads:** Images and frames are never transmitted anywhere by the framework, including by the `Integrate.ai_message` helper (which serializes structured JSON metadata only).
- **No face identity recognition by default:** `Detect.faces` performs anonymous face detection (bounding boxes and optional 5-point YuNet landmarks) only. Requesting `"identify": true` raises a catchable `"privacy"` fault.

## Input validation & safety

- Allocation limits prevent unbounded image buffer creation (256 MiB cap in `image.create`).
- JSON-RPC response lines are capped at 64 MiB in the C11 bridge.
- `SIGPIPE` is ignored so worker crashes convert to catchable POORIA errors instead of terminating the host VM.
- Optional pretrained model downloads (`scripts/fetch-models.py`) run only when manually invoked by a developer and support SHA-256 verification.

## Explicit non-claims

- POORIA Vision does **not** sandbox untrusted `.por` scripts or untrusted ONNX/model files; treat model weights and third-party scripts as trusted code.
- If a user explicitly opts out of `local_only` mode (`set_privacy_mode(false, true)`), stream security (TLS, credentials) is delegated to OpenCV/FFmpeg.

## Reporting vulnerabilities

Open a private security advisory on GitHub at `xpoorib/pooria-vision` rather than filing a public issue with exploit details.
