# Privacy & Local-Only Processing

POORIA Vision treats camera streams and images as sensitive local data by default.

## Defaults enforced in code

1. **`local_only = true` by default** — checked in BOTH `runtime/pv_bridge.c` and `backend/pooria_vision_engine/protocol.py`.
2. **No network sockets for vision IPC** — the native C11 runtime speaks to the local worker exclusively over anonymous OS pipes (`pipe()`).
3. **Explicit consent gate for network sources** — `http://`, `https://`, `rtsp://`, `rtmp://`, and `ftp://` inputs raise a catchable `"privacy"` error unless application code explicitly calls:
   ```pooria
   Vision.set_privacy_mode(false, true).
   ```
   Calling `Vision.set_privacy_mode(false, false)` is rejected.
4. **No face identity recognition by default** — `Detect.faces` only returns bounding boxes (and optional 5-point landmarks with YuNet). Passing `"identify": true` raises a catchable `"privacy"` error.
5. **No silent cloud fallback** — offline OCR (`RapidOCR`), face detection, object detection, and ONNX inference never contact external APIs. If an optional package or model file is absent, the call fails explicitly with a clear diagnostic.
6. **Metadata-only AI integration** — `Integrate.ai_message` serializes structured JSON detections/text only, never raw image bytes.
