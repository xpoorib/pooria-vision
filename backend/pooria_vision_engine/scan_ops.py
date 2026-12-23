"""QR code & barcode scanning/generation and offline OCR integration."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .protocol import EngineState, VisionError, image_meta, require_image


def _as_pts(pts: np.ndarray | None) -> list[list[float]]:
    if pts is None:
        return []
    arr = np.array(pts, dtype=np.float64).reshape(-1, 2)
    return [[float(p[0]), float(p[1])] for p in arr]


def qr_decode(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    detector = cv2.QRCodeDetector()
    codes = []
    if bool(params.get("multi", True)):
        ok, decoded_info, points, _ = detector.detectAndDecodeMulti(img)
        if ok and decoded_info:
            for idx, data in enumerate(decoded_info):
                if data:
                    pts = points[idx] if points is not None and idx < len(points) else None
                    codes.append({"data": str(data), "format": "QR_CODE", "points": _as_pts(pts)})
    if not codes:
        data, points, _ = detector.detectAndDecode(img)
        if data:
            codes.append({"data": str(data), "format": "QR_CODE", "points": _as_pts(points)})
    return {"count": len(codes), "codes": codes}


def qr_generate(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    data = str(params.get("data", ""))
    if not data:
        raise VisionError("arg", "qr_generate requires non-empty 'data'")
    box_size = max(2, int(params.get("box_size", 10)))
    border = max(1, int(params.get("border", 4)))
    try:
        import qrcode
    except ImportError as exc:
        raise VisionError("unsupported", "qrcode package not installed; install with pip install qrcode pillow") from exc
    qr = qrcode.QRCode(box_size=box_size, border=border)
    qr.add_data(data)
    qr.make(fit=True)
    pil_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    arr = np.array(pil_img, dtype=np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    meta = image_meta(state.images.put(bgr), bgr)
    meta["data"] = data
    return meta


def barcode_decode(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    if not hasattr(cv2, "barcode") or not hasattr(cv2.barcode, "BarcodeDetector"):
        raise VisionError("unsupported", "OpenCV barcode detector is not available in this build")
    detector = cv2.barcode.BarcodeDetector()
    res = detector.detectAndDecode(img)
    # OpenCV 4.8+/5.x returns (ok, decoded_info, decoded_type, points) or (retval, decoded_info, ...)
    codes = []
    if len(res) == 4:
        ok, decoded_info, decoded_type, points = res
        if ok and decoded_info:
            for idx, data in enumerate(decoded_info):
                if data:
                    fmt = str(decoded_type[idx]) if decoded_type and idx < len(decoded_type) else "BARCODE"
                    pts = points[idx] if points is not None and idx < len(points) else None
                    codes.append({"data": str(data), "format": fmt, "points": _as_pts(pts)})
    elif len(res) == 3:
        decoded_info, decoded_type, points = res
        for idx, data in enumerate(decoded_info or []):
            if data:
                fmt = str(decoded_type[idx]) if decoded_type and idx < len(decoded_type) else "BARCODE"
                pts = points[idx] if points is not None and idx < len(points) else None
                codes.append({"data": str(data), "format": fmt, "points": _as_pts(pts)})
    return {"count": len(codes), "codes": codes}


def _get_ocr(state: EngineState):
    if state.ocr_engine is not None:
        return state.ocr_engine
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:
        raise VisionError(
            "unsupported",
            "offline OCR requires rapidocr-onnxruntime (Apache-2.0 PP-OCR ONNX models); "
            "install with: pip install --no-deps rapidocr-onnxruntime pillow shapely pyclipper PyYAML six tqdm",
        ) from exc
    state.ocr_engine = RapidOCR()
    return state.ocr_engine


def ocr_text(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    engine = _get_ocr(state)
    min_score = float(params.get("min_score", 0.3))
    rgb_or_bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    results, elapse = engine(rgb_or_bgr)
    lines = []
    texts = []
    if results:
        for item in results:
            box, text, score = item[0], str(item[1]), float(item[2])
            if score < min_score:
                continue
            pts = [[float(p[0]), float(p[1])] for p in box]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            lines.append({
                "text": text,
                "score": score,
                "points": pts,
                "x": float(min(xs)),
                "y": float(min(ys)),
                "width": float(max(xs) - min(xs)),
                "height": float(max(ys) - min(ys)),
            })
            texts.append(text)
    return {
        "engine": "rapidocr_onnxruntime",
        "offline": True,
        "count": len(lines),
        "text": "\n".join(texts),
        "lines": lines,
        "elapsed": list(elapse) if elapse else [],
    }


def scan_capabilities(_state: EngineState, _params: dict[str, Any]) -> dict[str, Any]:
    has_ocr = False
    try:
        import rapidocr_onnxruntime  # noqa: F401
        has_ocr = True
    except ImportError:
        pass
    has_qr_gen = False
    try:
        import qrcode  # noqa: F401
        has_qr_gen = True
    except ImportError:
        pass
    return {
        "qr_decode": hasattr(cv2, "QRCodeDetector"),
        "qr_generate": has_qr_gen,
        "barcode_decode": hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"),
        "ocr_offline": has_ocr,
        "ocr_engine": "rapidocr_onnxruntime" if has_ocr else None,
    }


OPS = {
    "scan.qr_decode": qr_decode,
    "scan.qr_generate": qr_generate,
    "scan.barcode_decode": barcode_decode,
    "scan.ocr_text": ocr_text,
    "scan.capabilities": scan_capabilities,
}
