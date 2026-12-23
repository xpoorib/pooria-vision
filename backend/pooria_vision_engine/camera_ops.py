"""Camera capture, video read/write, device enumeration, and camera calibration."""
from __future__ import annotations

import glob
import json
import os
from typing import Any

import cv2
import numpy as np

from .protocol import EngineState, VisionError, image_meta, require_image


def _cap_info(hid: int, cap: cv2.VideoCapture, source: str) -> dict[str, Any]:
    return {
        "id": hid,
        "source": source,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "is_open": bool(cap.isOpened()),
    }


def camera_list_devices(_state: EngineState, _params: dict[str, Any]) -> dict[str, Any]:
    devices = []
    if os.path.isdir("/dev"):
        for path in sorted(glob.glob("/dev/video*")):
            suffix = path.replace("/dev/video", "")
            idx = int(suffix) if suffix.isdigit() else -1
            devices.append({"index": idx, "path": path})
    return {"count": len(devices), "devices": devices}


def camera_open_device(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    index = int(params.get("index", 0))
    if index < 0:
        raise VisionError("arg", "camera index must be >= 0")
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        raise VisionError("camera", f"failed to open camera device {index} (no local device available or busy)")
    if "width" in params:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(params["width"]))
    if "height" in params:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(params["height"]))
    if "fps" in params:
        cap.set(cv2.CAP_PROP_FPS, float(params["fps"]))
    hid = state.captures.put(cap)
    return _cap_info(hid, cap, f"device:{index}")


def camera_open_video(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    path = state.require_local_path(str(params.get("path", "")), "video")
    if not path.lower().startswith(("http://", "https://", "rtsp://", "rtmp://")):
        if not os.path.isfile(path):
            raise VisionError("io", f"video file not found: {path}")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise VisionError("io", f"failed to open video source: {path}")
    hid = state.captures.put(cap)
    return _cap_info(hid, cap, path)


def camera_read(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    cap = state.captures.get(int(params["capture_id"]))
    ok, frame = cap.read()
    if not ok or frame is None:
        return {"ok": False, "eof": True, "image": None}
    meta = image_meta(state.images.put(frame), frame)
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    return {"ok": True, "eof": False, "frame_index": pos, "image": meta}


def camera_seek(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    cap = state.captures.get(int(params["capture_id"]))
    frame_index = max(0, int(params.get("frame_index", 0)))
    ok = cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    return {"ok": bool(ok), "frame_index": int(cap.get(cv2.CAP_PROP_POS_FRAMES))}


def camera_set_resolution(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    cap = state.captures.get(int(params["capture_id"]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(params["width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(params["height"]))
    return _cap_info(int(params["capture_id"]), cap, "")


def camera_info(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    hid = int(params["capture_id"])
    cap = state.captures.get(hid)
    return _cap_info(hid, cap, "")


def camera_release(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    cap = state.captures.remove(int(params.get("capture_id", -1)))
    if cap is not None:
        cap.release()
        return {"released": True}
    return {"released": False}


def writer_open(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    path = state.require_local_path(str(params.get("path", "")), "output video")
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    w = int(params.get("width", 640))
    h = int(params.get("height", 480))
    fps = float(params.get("fps", 30.0))
    codec = str(params.get("codec", "MJPG"))[:4].ljust(4)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not writer.isOpened():
        writer.release()
        raise VisionError("io", f"failed to open VideoWriter for {path} (codec={codec})")
    hid = state.writers.put(writer)
    return {"id": hid, "path": path, "width": w, "height": h, "fps": fps, "codec": codec}


def writer_write(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    writer = state.writers.get(int(params["writer_id"]))
    img = require_image(state, params)
    frame = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    writer.write(frame)
    return {"ok": True}


def writer_release(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    writer = state.writers.remove(int(params.get("writer_id", -1)))
    if writer is not None:
        writer.release()
        return {"released": True}
    return {"released": False}


def calibrate_chessboard(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    image_ids = params.get("image_ids", [])
    if len(image_ids) < 1:
        raise VisionError("arg", "calibrate_chessboard requires at least 1 image ID")
    cols = int(params.get("cols", 9))
    rows = int(params.get("rows", 6))
    square_size = float(params.get("square_size", 1.0))
    pattern_size = (cols, rows)

    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size

    obj_points = []
    img_points = []
    img_size = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    used_indices = []

    for idx, iid in enumerate(image_ids):
        img = state.images.get(int(iid))
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if found:
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(refined)
            used_indices.append(idx)

    if len(obj_points) == 0:
        return {"calibrated": False, "views_used": 0, "views_total": len(image_ids), "reason": "no chessboard corners detected"}

    rms, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, img_size, None, None)
    calib = {
        "image_width": int(img_size[0]),
        "image_height": int(img_size[1]),
        "camera_matrix": [[float(v) for v in row] for row in mtx],
        "dist_coeffs": [float(v) for v in dist.flatten()],
        "reprojection_error": float(rms),
        "views_used": len(obj_points),
        "views_total": len(image_ids),
        "used_indices": used_indices,
    }
    hid = state.calibrations.put(calib)
    return {"id": hid, "calibrated": True, **calib}


def calibration_save(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    calib = state.calibrations.get(int(params["calibration_id"]))
    path = state.require_local_path(str(params.get("path", "")), "calibration")
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)
    return {"saved": True, "path": path}


def calibration_load(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    path = state.require_local_path(str(params.get("path", "")), "calibration")
    if not os.path.isfile(path):
        raise VisionError("io", f"calibration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        calib = json.load(f)
    if "camera_matrix" not in calib or "dist_coeffs" not in calib:
        raise VisionError("format", "calibration JSON missing camera_matrix or dist_coeffs")
    hid = state.calibrations.put(calib)
    return {"id": hid, **calib}


def _get_calib_arrays(state: EngineState, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "calibration_id" in params:
        calib = state.calibrations.get(int(params["calibration_id"]))
        mtx = np.array(calib["camera_matrix"], dtype=np.float64)
        dist = np.array(calib["dist_coeffs"], dtype=np.float64)
    else:
        mtx = np.array(params["camera_matrix"], dtype=np.float64)
        dist = np.array(params.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
    return mtx, dist


def camera_undistort(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    mtx, dist = _get_calib_arrays(state, params)
    out = cv2.undistort(img, mtx, dist)
    return image_meta(state.images.put(out), out)


def camera_solve_pnp(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    obj_pts = np.array(params.get("object_points", []), dtype=np.float64)
    img_pts = np.array(params.get("image_points", []), dtype=np.float64)
    if len(obj_pts) < 4 or len(img_pts) != len(obj_pts):
        raise VisionError("arg", "solve_pnp requires >= 4 matching object_points and image_points")
    mtx, dist = _get_calib_arrays(state, params)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, mtx, dist)
    if not ok:
        return {"ok": False}
    return {
        "ok": True,
        "rvec": [float(v) for v in rvec.flatten()],
        "tvec": [float(v) for v in tvec.flatten()],
    }


def camera_project_points(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    obj_pts = np.array(params.get("object_points", []), dtype=np.float64)
    rvec = np.array(params.get("rvec", [0, 0, 0]), dtype=np.float64)
    tvec = np.array(params.get("tvec", [0, 0, 1]), dtype=np.float64)
    mtx, dist = _get_calib_arrays(state, params)
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, mtx, dist)
    return {"points": [[float(p[0][0]), float(p[0][1])] for p in proj]}


OPS = {
    "camera.list_devices": camera_list_devices,
    "camera.open_device": camera_open_device,
    "camera.open_video": camera_open_video,
    "camera.read": camera_read,
    "camera.seek": camera_seek,
    "camera.set_resolution": camera_set_resolution,
    "camera.info": camera_info,
    "camera.release": camera_release,
    "writer.open": writer_open,
    "writer.write": writer_write,
    "writer.release": writer_release,
    "camera.calibrate_chessboard": calibrate_chessboard,
    "camera.calibration_save": calibration_save,
    "camera.calibration_load": calibration_load,
    "camera.undistort": camera_undistort,
    "camera.solve_pnp": camera_solve_pnp,
    "camera.project_points": camera_project_points,
}
