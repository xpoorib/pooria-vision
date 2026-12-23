"""Unified operation dispatch table and session/privacy/device handlers."""
from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np

from . import __version__
from . import camera_ops, core_ops, detect_ops, feature_ops, filter_ops, geometry_ops, scan_ops, segment_ops
from .protocol import EngineState, VisionError, sanitize_json

OpFn = Callable[[EngineState, dict[str, Any]], dict[str, Any]]


def _vision_status(state: EngineState, _params: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": __version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "local_only": state.local_only,
        "network_consent": state.network_consent,
        "allow_identity": state.allow_identity,
        "device": state.device_info(),
        "handles": {
            "images": state.images.count(),
            "captures": state.captures.count(),
            "writers": state.writers.count(),
            "subtractors": state.subtractors.count(),
            "trackers": state.trackers.count(),
            "iou_trackers": state.iou_trackers.count(),
            "models": state.models.count(),
            "calibrations": state.calibrations.count(),
        },
        "features": {
            "sift": hasattr(cv2, "SIFT_create"),
            "orb": hasattr(cv2, "ORB_create"),
            "akaze": hasattr(cv2, "AKAZE_create"),
            "brisk": hasattr(cv2, "BRISK_create"),
            "aruco": hasattr(cv2, "aruco"),
            "qr_decode": hasattr(cv2, "QRCodeDetector"),
            "barcode_decode": hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"),
            "csrt_tracker": hasattr(cv2, "TrackerCSRT_create"),
            "kcf_tracker": hasattr(cv2, "TrackerKCF_create"),
            "mil_tracker": hasattr(cv2, "TrackerMIL_create"),
            "yunet_face": hasattr(cv2, "FaceDetectorYN"),
            "hog_person": hasattr(cv2, "HOGDescriptor"),
            "ocr_offline": scan_ops.scan_capabilities(state, {})["ocr_offline"],
        },
    }


def _vision_device_info(state: EngineState, _params: dict[str, Any]) -> dict[str, Any]:
    return state.device_info()


def _vision_set_device(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    return state.set_device(str(params.get("device", "cpu")))


def _vision_set_privacy(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    state.local_only = bool(params.get("local_only", True))
    state.network_consent = bool(params.get("network_consent", False))
    return {"local_only": state.local_only, "network_consent": state.network_consent}


def _vision_ping(_state: EngineState, _params: dict[str, Any]) -> dict[str, Any]:
    return {"pong": True, "version": __version__}


def _vision_shutdown(state: EngineState, _params: dict[str, Any]) -> dict[str, Any]:
    state.shutdown()
    return {"shutdown": True}


def build_dispatch_table() -> dict[str, OpFn]:
    table: dict[str, OpFn] = {
        "vision.ping": _vision_ping,
        "vision.status": _vision_status,
        "vision.device_info": _vision_device_info,
        "vision.set_device": _vision_set_device,
        "vision.set_privacy": _vision_set_privacy,
        "vision.shutdown": _vision_shutdown,
    }
    for mod in (core_ops, filter_ops, segment_ops, feature_ops, camera_ops, geometry_ops, scan_ops, detect_ops):
        table.update(mod.OPS)
    return table


DISPATCH = build_dispatch_table()


def handle_request(state: EngineState, req: dict[str, Any]) -> dict[str, Any]:
    req_id = req.get("id", 0)
    op = str(req.get("op", ""))
    params = req.get("params", {})
    if not isinstance(params, dict):
        return {"id": req_id, "ok": False, "error": {"kind": "arg", "message": "params must be a JSON object"}}
    handler = DISPATCH.get(op)
    if handler is None:
        return {"id": req_id, "ok": False, "error": {"kind": "unknown_op", "message": f"unknown vision operation: {op}"}}
    try:
        result = handler(state, params)
        return {"id": req_id, "ok": True, "result": sanitize_json(result)}
    except VisionError as exc:
        return {"id": req_id, "ok": False, "error": {"kind": exc.kind, "message": exc.message}}
    except Exception as exc:
        return {"id": req_id, "ok": False, "error": {"kind": "backend", "message": f"{type(exc).__name__}: {exc}"}}
