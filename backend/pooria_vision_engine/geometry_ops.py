"""Perspective/affine warps, document scanning, and ArUco/AprilTag marker detection."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .protocol import EngineState, VisionError, image_meta, require_image

_ARUCO_DICTS: dict[str, int] = {
    "4x4_50": cv2.aruco.DICT_4X4_50,
    "4x4_100": cv2.aruco.DICT_4X4_100,
    "4x4_250": cv2.aruco.DICT_4X4_250,
    "5x5_50": cv2.aruco.DICT_5X5_50,
    "5x5_100": cv2.aruco.DICT_5X5_100,
    "5x5_250": cv2.aruco.DICT_5X5_250,
    "6x6_50": cv2.aruco.DICT_6X6_50,
    "6x6_100": cv2.aruco.DICT_6X6_100,
    "6x6_250": cv2.aruco.DICT_6X6_250,
    "apriltag_16h5": cv2.aruco.DICT_APRILTAG_16h5,
    "apriltag_36h11": cv2.aruco.DICT_APRILTAG_36h11,
}


def _store(state: EngineState, img: np.ndarray) -> dict[str, Any]:
    return image_meta(state.images.put(img), img)


def _order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def get_perspective_transform(_state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    src = np.array(params.get("src", []), dtype=np.float32)
    dst = np.array(params.get("dst", []), dtype=np.float32)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise VisionError("arg", "src and dst must each be 4 [x, y] points")
    mat = cv2.getPerspectiveTransform(src, dst)
    return {"matrix": [[float(v) for v in row] for row in mat]}


def warp_perspective(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    mat = np.array(params.get("matrix", []), dtype=np.float64)
    if mat.shape != (3, 3):
        raise VisionError("arg", "perspective matrix must be 3x3")
    w = int(params.get("width", img.shape[1]))
    h = int(params.get("height", img.shape[0]))
    out = cv2.warpPerspective(img, mat, (w, h))
    return _store(state, out)


def warp_affine(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    mat = np.array(params.get("matrix", []), dtype=np.float64)
    if mat.shape != (2, 3):
        raise VisionError("arg", "affine matrix must be 2x3")
    w = int(params.get("width", img.shape[1]))
    h = int(params.get("height", img.shape[0]))
    out = cv2.warpAffine(img, mat, (w, h))
    return _store(state, out)


def four_point_transform(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    pts = np.array(params.get("points", []), dtype=np.float32)
    if pts.shape != (4, 2):
        raise VisionError("arg", "points must contain exactly 4 [x, y] corners")
    rect = _order_points(pts)
    tl, tr, br, bl = rect
    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_w = int(params.get("width", max(1, int(round(max(width_a, width_b))))))
    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_h = int(params.get("height", max(1, int(round(max(height_a, height_b))))))
    dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(img, mat, (max_w, max_h))
    meta = _store(state, warped)
    meta["ordered_points"] = [[float(p[0]), float(p[1])] for p in rect]
    return meta


def detect_document_quad(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    low = float(params.get("canny_low", 50.0))
    high = float(params.get("canny_high", 150.0))
    edges = cv2.Canny(blurred, low, high)
    edges = cv2.dilate(edges, None, iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]
    img_area = float(gray.shape[0] * gray.shape[1])
    min_ratio = float(params.get("min_area_ratio", 0.05))
    for cnt in cnts:
        area = float(cv2.contourArea(cnt))
        if area < img_area * min_ratio:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            ordered = _order_points(approx.reshape(4, 2).astype(np.float32))
            return {
                "found": True,
                "area": area,
                "area_ratio": float(area / max(1.0, img_area)),
                "points": [[float(p[0]), float(p[1])] for p in ordered],
            }
    return {"found": False, "area": 0.0, "area_ratio": 0.0, "points": []}


def _get_aruco_dict(name: str):
    key = name.lower()
    if key not in _ARUCO_DICTS:
        raise VisionError("arg", f"unknown marker dictionary '{name}'; supported: {', '.join(_ARUCO_DICTS)}")
    return cv2.aruco.getPredefinedDictionary(_ARUCO_DICTS[key])


def generate_marker(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    dict_name = str(params.get("dictionary", "4x4_50")).lower()
    marker_id = int(params.get("marker_id", 0))
    size = max(16, int(params.get("size", 200)))
    border = max(0, int(params.get("border", 20)))
    dictionary = _get_aruco_dict(dict_name)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    if border > 0:
        marker = cv2.copyMakeBorder(marker, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
    meta = _store(state, marker)
    meta["dictionary"] = dict_name
    meta["marker_id"] = marker_id
    return meta


def detect_markers(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dict_name = str(params.get("dictionary", "4x4_50")).lower()
    dictionary = _get_aruco_dict(dict_name)
    det_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, det_params)
    corners, ids, _rejected = detector.detectMarkers(gray)
    markers = []
    if ids is not None:
        for i, mid in enumerate(ids.flatten()):
            pts = corners[i].reshape(4, 2)
            cx = float(np.mean(pts[:, 0]))
            cy = float(np.mean(pts[:, 1]))
            markers.append({
                "id": int(mid),
                "corners": [[float(p[0]), float(p[1])] for p in pts],
                "cx": cx,
                "cy": cy,
            })
    return {"dictionary": dict_name, "count": len(markers), "markers": markers}


def estimate_marker_pose(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    """Estimate 6-DoF marker pose via solvePnP (SOLVEPNP_IPPE_SQUARE, OpenCV 4.7+/5.x)."""
    corners = np.array(params.get("corners", []), dtype=np.float64)
    if corners.shape != (4, 2):
        raise VisionError("arg", "corners must be 4 [x, y] image points")
    marker_length = float(params.get("marker_length", 0.05))
    if "calibration_id" in params:
        calib = state.calibrations.get(int(params["calibration_id"]))
        mtx = np.array(calib["camera_matrix"], dtype=np.float64)
        dist = np.array(calib["dist_coeffs"], dtype=np.float64)
    else:
        mtx = np.array(params["camera_matrix"], dtype=np.float64)
        dist = np.array(params.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
    half = marker_length / 2.0
    obj_pts = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, corners, mtx, dist, flags=flag)
    if not ok:
        return {"ok": False}
    return {
        "ok": True,
        "marker_length": marker_length,
        "rvec": [float(v) for v in rvec.flatten()],
        "tvec": [float(v) for v in tvec.flatten()],
    }


OPS = {
    "geometry.get_perspective_transform": get_perspective_transform,
    "geometry.warp_perspective": warp_perspective,
    "geometry.warp_affine": warp_affine,
    "geometry.four_point_transform": four_point_transform,
    "geometry.detect_document_quad": detect_document_quad,
    "geometry.generate_marker": generate_marker,
    "geometry.detect_markers": detect_markers,
    "geometry.estimate_marker_pose": estimate_marker_pose,
}
