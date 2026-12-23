"""Protocol helpers, handle management, privacy guard, and device selection."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


class VisionError(Exception):
    """Structured error mapped to a catchable POORIA Error(kind, message)."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


class HandleStore:
    """Generation-checked integer handle table for live in-memory resources."""

    def __init__(self, label: str) -> None:
        self._label = label
        self._items: dict[int, Any] = {}
        self._next_id = 1

    def put(self, value: Any) -> int:
        hid = self._next_id
        self._next_id += 1
        self._items[hid] = value
        return hid

    def get(self, hid: int) -> Any:
        hid = int(hid)
        if hid not in self._items:
            raise VisionError("handle", f"invalid or released {self._label} handle: {hid}")
        return self._items[hid]

    def remove(self, hid: int) -> Any | None:
        return self._items.pop(int(hid), None)

    def count(self) -> int:
        return len(self._items)

    def clear(self, closer=None) -> int:
        items = list(self._items.values())
        self._items.clear()
        if closer is not None:
            for obj in items:
                try:
                    closer(obj)
                except Exception:
                    pass
        return len(items)


def _detect_ort_providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


def _preferred_ort_providers(requested: str) -> list[str]:
    available = _detect_ort_providers()
    req = (requested or "cpu").strip().lower()
    mapping = {
        "cpu": ["CPUExecutionProvider"],
        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "tensorrt": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        "rocm": ["ROCMExecutionProvider", "CPUExecutionProvider"],
        "directml": ["DmlExecutionProvider", "CPUExecutionProvider"],
        "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        "openvino": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
        "opencl": ["CPUExecutionProvider"],  # OpenCV UMat/ocl handles OpenCL; ORT uses CPU fallback
        "auto": [
            "CUDAExecutionProvider",
            "TensorrtExecutionProvider",
            "ROCMExecutionProvider",
            "DmlExecutionProvider",
            "CoreMLExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ],
    }
    desired = mapping.get(req)
    if desired is None:
        raise VisionError("config", f"unsupported device '{requested}'")
    if not available:
        return ["CPUExecutionProvider"]
    picked = [p for p in desired if p in available]
    if not picked:
        picked = ["CPUExecutionProvider"]
    return picked


@dataclass
class EngineState:
    images: HandleStore = field(default_factory=lambda: HandleStore("image"))
    captures: HandleStore = field(default_factory=lambda: HandleStore("capture"))
    writers: HandleStore = field(default_factory=lambda: HandleStore("writer"))
    subtractors: HandleStore = field(default_factory=lambda: HandleStore("bg_subtractor"))
    trackers: HandleStore = field(default_factory=lambda: HandleStore("tracker"))
    iou_trackers: HandleStore = field(default_factory=lambda: HandleStore("iou_tracker"))
    models: HandleStore = field(default_factory=lambda: HandleStore("model"))
    calibrations: HandleStore = field(default_factory=lambda: HandleStore("calibration"))
    ocr_engine: Any = None
    local_only: bool = True
    network_consent: bool = False
    preferred_device: str = "cpu"
    allow_identity: bool = False  # Disabled by default for privacy!

    def __post_init__(self) -> None:
        env_local = os.environ.get("POORIA_VISION_LOCAL_ONLY", "1")
        self.local_only = env_local not in ("0", "false", "False", "no")

    def require_local_path(self, path: str, purpose: str = "file") -> str:
        if not isinstance(path, str) or not path.strip():
            raise VisionError("arg", f"{purpose} path must be a non-empty string")
        low = path.strip().lower()
        if low.startswith(("http://", "https://", "rtsp://", "rtmp://", "ftp://")):
            if self.local_only and not self.network_consent:
                raise VisionError(
                    "privacy",
                    f"network source '{path}' blocked while local_only privacy mode is active; "
                    "call Vision.set_privacy_mode(false, true) with explicit user consent to allow",
                )
        return os.path.expanduser(path)

    def device_info(self) -> dict[str, Any]:
        ort_providers = _detect_ort_providers()
        cuda_count = 0
        try:
            if hasattr(cv2, "cuda"):
                cuda_count = int(cv2.cuda.getCudaEnabledDeviceCount())
        except Exception:
            cuda_count = 0
        has_opencl = False
        try:
            has_opencl = bool(cv2.ocl.haveOpenCL())
        except Exception:
            has_opencl = False
        gpu_providers = [
            p for p in ort_providers
            if p not in ("CPUExecutionProvider", "AzureExecutionProvider")
        ]
        return {
            "preferred_device": self.preferred_device,
            "active_ort_providers": _preferred_ort_providers(self.preferred_device),
            "available_ort_providers": ort_providers,
            "opencv_cuda_devices": cuda_count,
            "opencv_opencl_available": has_opencl,
            "opencv_opencl_enabled": bool(cv2.ocl.useOpenCL()) if has_opencl else False,
            "gpu_available": bool(cuda_count > 0 or gpu_providers),
        }

    def set_device(self, device: str) -> dict[str, Any]:
        req = (device or "cpu").strip().lower()
        providers = _preferred_ort_providers(req)
        self.preferred_device = req
        try:
            if req in ("opencl", "auto") and cv2.ocl.haveOpenCL():
                cv2.ocl.setUseOpenCL(True)
            elif req == "cpu" and cv2.ocl.haveOpenCL():
                cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass
        info = self.device_info()
        info["active_ort_providers"] = providers
        return info

    def shutdown(self) -> None:
        self.images.clear()
        self.captures.clear(closer=lambda c: c.release())
        self.writers.clear(closer=lambda w: w.release())
        self.subtractors.clear()
        self.trackers.clear()
        self.iou_trackers.clear()
        self.models.clear()
        self.calibrations.clear()


def require_image(state: EngineState, params: dict[str, Any], key: str = "image_id") -> np.ndarray:
    if key not in params:
        raise VisionError("arg", f"missing required parameter '{key}'")
    img = state.images.get(int(params[key]))
    return img


def image_meta(hid: int, img: np.ndarray) -> dict[str, Any]:
    h, w = img.shape[:2]
    c = 1 if img.ndim == 2 else int(img.shape[2])
    return {
        "id": int(hid),
        "width": int(w),
        "height": int(h),
        "channels": int(c),
        "dtype": str(img.dtype),
        "bytes": int(img.nbytes),
    }


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types into strict JSON-serializable Python values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return 0.0
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return 0.0 if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return str(obj)
