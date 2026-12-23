"""Image segmentation: thresholding, color masking, contours, k-means, GrabCut, Watershed."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .protocol import EngineState, VisionError, image_meta, require_image


def _store(state: EngineState, img: np.ndarray) -> dict[str, Any]:
    return image_meta(state.images.put(img), img)


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def segment_threshold(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _gray(require_image(state, params))
    thresh = float(params.get("thresh", 127.0))
    max_val = float(params.get("max_val", 255.0))
    mode = str(params.get("mode", "binary")).lower()
    modes = {
        "binary": cv2.THRESH_BINARY,
        "binary_inv": cv2.THRESH_BINARY_INV,
        "trunc": cv2.THRESH_TRUNC,
        "tozero": cv2.THRESH_TOZERO,
        "tozero_inv": cv2.THRESH_TOZERO_INV,
    }
    if mode not in modes:
        raise VisionError("arg", f"unknown threshold mode '{mode}'")
    used, out = cv2.threshold(img, thresh, max_val, modes[mode])
    meta = _store(state, out)
    meta["threshold"] = float(used)
    return meta


def segment_otsu(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _gray(require_image(state, params))
    max_val = float(params.get("max_val", 255.0))
    flag = cv2.THRESH_BINARY_INV if params.get("invert", False) else cv2.THRESH_BINARY
    used, out = cv2.threshold(img, 0, max_val, flag | cv2.THRESH_OTSU)
    meta = _store(state, out)
    meta["threshold"] = float(used)
    return meta


def segment_adaptive(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _gray(require_image(state, params))
    max_val = float(params.get("max_val", 255.0))
    method = str(params.get("method", "gaussian")).lower()
    amethod = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
    ttype = cv2.THRESH_BINARY_INV if params.get("invert", False) else cv2.THRESH_BINARY
    block_size = max(3, int(params.get("block_size", 11)))
    if block_size % 2 == 0:
        block_size += 1
    c_val = float(params.get("c", 2.0))
    out = cv2.adaptiveThreshold(img, max_val, amethod, ttype, block_size, c_val)
    return _store(state, out)


def segment_in_range(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    lower = np.array(params.get("lower", [0, 0, 0]), dtype=np.uint8)
    upper = np.array(params.get("upper", [255, 255, 255]), dtype=np.uint8)
    mask = cv2.inRange(img, lower, upper)
    meta = _store(state, mask)
    meta["nonzero"] = int(cv2.countNonZero(mask))
    meta["ratio"] = float(meta["nonzero"] / max(1, mask.size))
    return meta


def segment_connected_components(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    mask = _gray(require_image(state, params))
    min_area = int(params.get("min_area", 0))
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        components.append({
            "label": i,
            "x": int(stats[i, cv2.CC_STAT_LEFT]),
            "y": int(stats[i, cv2.CC_STAT_TOP]),
            "width": int(stats[i, cv2.CC_STAT_WIDTH]),
            "height": int(stats[i, cv2.CC_STAT_HEIGHT]),
            "area": area,
            "cx": float(centroids[i, 0]),
            "cy": float(centroids[i, 1]),
        })
    label_vis = (labels * (255 // max(1, num_labels))).astype(np.uint8)
    return {"count": len(components), "components": components, "label_image": _store(state, label_vis)}


def segment_contours(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    mask = _gray(require_image(state, params))
    min_area = float(params.get("min_area", 0.0))
    max_contours = int(params.get("max_contours", 200))
    approx_eps = float(params.get("approx_epsilon", 0.0))
    external_only = bool(params.get("external_only", True))
    mode = cv2.RETR_EXTERNAL if external_only else cv2.RETR_LIST
    contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
    items = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        peri = float(cv2.arcLength(cnt, True))
        pts = cnt
        if approx_eps > 0.0:
            pts = cv2.approxPolyDP(cnt, approx_eps * peri, True)
        x, y, w, h = cv2.boundingRect(cnt)
        m = cv2.moments(cnt)
        cx = float(m["m10"] / m["m00"]) if m["m00"] != 0 else float(x + w / 2.0)
        cy = float(m["m01"] / m["m00"]) if m["m00"] != 0 else float(y + h / 2.0)
        items.append({
            "area": area,
            "perimeter": peri,
            "vertices": int(len(pts)),
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "cx": cx,
            "cy": cy,
            "points": [[int(p[0][0]), int(p[0][1])] for p in pts[:64]],
        })
    items.sort(key=lambda c: c["area"], reverse=True)
    return {"count": len(items), "contours": items[:max_contours]}


def segment_kmeans(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _bgr(require_image(state, params))
    k = max(2, min(32, int(params.get("k", 4))))
    attempts = max(1, min(10, int(params.get("attempts", 3))))
    data = img.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    compactness, labels, centers = cv2.kmeans(
        data, k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
    )
    centers_u8 = np.uint8(centers)
    segmented = centers_u8[labels.flatten()].reshape(img.shape)
    counts = np.bincount(labels.flatten(), minlength=k)
    meta = _store(state, segmented)
    meta["k"] = k
    meta["compactness"] = float(compactness)
    meta["centers"] = [[int(v) for v in c] for c in centers_u8]
    meta["ratios"] = [float(cnt / max(1, data.shape[0])) for cnt in counts]
    return meta


def segment_grabcut(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _bgr(require_image(state, params))
    h, w = img.shape[:2]
    rect = (
        int(params.get("x", w // 8)),
        int(params.get("y", h // 8)),
        int(params.get("width", max(1, w * 3 // 4))),
        int(params.get("height", max(1, h * 3 // 4))),
    )
    iters = max(1, min(20, int(params.get("iterations", 5))))
    mask = np.zeros((h, w), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, rect, bg_model, fg_model, iters, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where((mask == 2) | (mask == 0), 0, 255).astype(np.uint8)
    meta = _store(state, fg_mask)
    meta["foreground_ratio"] = float(cv2.countNonZero(fg_mask) / max(1, fg_mask.size))
    return meta


def segment_watershed(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _bgr(require_image(state, params))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    dist_ratio = float(params.get("dist_ratio", 0.5))
    _, sure_fg = cv2.threshold(dist, dist_ratio * float(dist.max() + 1e-6), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    ws_markers = cv2.watershed(img.copy(), markers)
    vis = img.copy()
    vis[ws_markers == -1] = [0, 0, 255]
    regions = max(0, int(num_labels) - 1)
    meta = _store(state, vis)
    meta["regions"] = regions
    return meta


def segment_mask_apply(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    mask = _gray(require_image(state, params, "mask_id"))
    if mask.shape[:2] != img.shape[:2]:
        raise VisionError("arg", "mask dimensions must match image dimensions")
    out = cv2.bitwise_and(img, img, mask=mask)
    return _store(state, out)


OPS = {
    "segment.threshold": segment_threshold,
    "segment.otsu": segment_otsu,
    "segment.adaptive": segment_adaptive,
    "segment.in_range": segment_in_range,
    "segment.connected_components": segment_connected_components,
    "segment.contours": segment_contours,
    "segment.kmeans": segment_kmeans,
    "segment.grabcut": segment_grabcut,
    "segment.watershed": segment_watershed,
    "segment.mask_apply": segment_mask_apply,
}
