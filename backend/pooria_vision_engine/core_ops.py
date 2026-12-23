"""Core image I/O, geometric transforms, color spaces, drawing, and quality metrics."""
from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

from .protocol import EngineState, VisionError, image_meta, require_image

_COLOR_CODES: dict[str, int] = {
    "bgr2rgb": cv2.COLOR_BGR2RGB,
    "rgb2bgr": cv2.COLOR_RGB2BGR,
    "bgr2gray": cv2.COLOR_BGR2GRAY,
    "rgb2gray": cv2.COLOR_RGB2GRAY,
    "gray2bgr": cv2.COLOR_GRAY2BGR,
    "gray2rgb": cv2.COLOR_GRAY2RGB,
    "bgr2hsv": cv2.COLOR_BGR2HSV,
    "hsv2bgr": cv2.COLOR_HSV2BGR,
    "rgb2hsv": cv2.COLOR_RGB2HSV,
    "hsv2rgb": cv2.COLOR_HSV2RGB,
    "bgr2lab": cv2.COLOR_BGR2LAB,
    "lab2bgr": cv2.COLOR_LAB2BGR,
    "bgr2ycrcb": cv2.COLOR_BGR2YCrCb,
    "ycrcb2bgr": cv2.COLOR_YCrCb2BGR,
    "bgr2hls": cv2.COLOR_BGR2HLS,
    "hls2bgr": cv2.COLOR_HLS2BGR,
    "bgr2bgra": cv2.COLOR_BGR2BGRA,
    "bgra2bgr": cv2.COLOR_BGRA2BGR,
    "bgr2rgba": cv2.COLOR_BGR2RGBA,
    "rgba2bgr": cv2.COLOR_RGBA2BGR,
    "bgra2rgba": cv2.COLOR_BGRA2RGBA,
    "rgba2bgra": cv2.COLOR_RGBA2BGRA,
    "gray2bgra": cv2.COLOR_GRAY2BGRA,
    "gray2rgba": cv2.COLOR_GRAY2RGBA,
}

_INTERP_CODES: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}


def _store(state: EngineState, img: np.ndarray) -> dict[str, Any]:
    hid = state.images.put(img)
    return image_meta(hid, img)


def _as_color(color: Any, channels: int = 3) -> tuple[int, ...]:
    if isinstance(color, (int, float)):
        v = int(max(0, min(255, color)))
        return (v,) if channels == 1 else tuple([v] * channels)
    vals = [int(max(0, min(255, x))) for x in color]
    if channels == 1:
        return (vals[0],)
    while len(vals) < channels:
        vals.append(255 if len(vals) == 3 else 0)
    return tuple(vals[:channels])


def image_load(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    path = state.require_local_path(str(params.get("path", "")), "image")
    mode = str(params.get("mode", "color")).lower()
    flags = {
        "color": cv2.IMREAD_COLOR,
        "gray": cv2.IMREAD_GRAYSCALE,
        "grayscale": cv2.IMREAD_GRAYSCALE,
        "unchanged": cv2.IMREAD_UNCHANGED,
    }.get(mode, cv2.IMREAD_COLOR)
    if not os.path.isfile(path):
        raise VisionError("io", f"image file not found: {path}")
    img = cv2.imread(path, flags)
    if img is None:
        raise VisionError("io", f"failed to decode image: {path}")
    return _store(state, img)


def image_save(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    path = state.require_local_path(str(params.get("path", "")), "output image")
    quality = int(params.get("quality", 95))
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    encode_params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, max(1, min(100, quality))]
    elif ext == ".png":
        encode_params = [cv2.IMWRITE_PNG_COMPRESSION, max(0, min(9, int(params.get("compression", 3))))]
    elif ext == ".webp":
        encode_params = [cv2.IMWRITE_WEBP_QUALITY, max(1, min(100, quality))]
    ok = cv2.imwrite(path, img, encode_params)
    if not ok:
        raise VisionError("io", f"failed to save image: {path}")
    return {"saved": True, "path": path, "bytes": int(os.path.getsize(path))}


def image_create(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    w = int(params.get("width", 0))
    h = int(params.get("height", 0))
    c = int(params.get("channels", 3))
    if w <= 0 or h <= 0 or c not in (1, 3, 4):
        raise VisionError("arg", "width and height must be > 0 and channels must be 1, 3, or 4")
    if w * h * c > 256 * 1024 * 1024:
        raise VisionError("arg", "image size exceeds 256 MiB safety limit")
    color = _as_color(params.get("color", [0, 0, 0]), c)
    if c == 1:
        img = np.full((h, w), color[0], dtype=np.uint8)
    else:
        img = np.full((h, w, c), color, dtype=np.uint8)
    return _store(state, img)


def image_clone(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    return _store(state, img.copy())


def image_release(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    hid = int(params.get("image_id", -1))
    removed = state.images.remove(hid) is not None
    return {"released": removed, "active_images": state.images.count()}


def image_release_all(state: EngineState, _params: dict[str, Any]) -> dict[str, Any]:
    count = state.images.clear()
    return {"released_count": count, "active_images": 0}


def image_info(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    hid = int(params.get("image_id", -1))
    img = require_image(state, params)
    return image_meta(hid, img)


def image_get_pixel(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    x = int(params.get("x", 0))
    y = int(params.get("y", 0))
    h, w = img.shape[:2]
    if x < 0 or y < 0 or x >= w or y >= h:
        raise VisionError("bounds", f"pixel ({x}, {y}) out of bounds for {w}x{h}")
    px = img[y, x]
    values = [int(px)] if img.ndim == 2 else [int(v) for v in px]
    return {"x": x, "y": y, "values": values}


def image_set_pixel(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    x = int(params.get("x", 0))
    y = int(params.get("y", 0))
    h, w = img.shape[:2]
    if x < 0 or y < 0 or x >= w or y >= h:
        raise VisionError("bounds", f"pixel ({x}, {y}) out of bounds for {w}x{h}")
    c = 1 if img.ndim == 2 else img.shape[2]
    val = _as_color(params.get("values", [0]), c)
    img[y, x] = val[0] if c == 1 else val
    return {"ok": True}


def image_resize(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    w = int(params.get("width", 0))
    h = int(params.get("height", 0))
    interp_name = str(params.get("interpolation", "linear")).lower()
    if interp_name not in _INTERP_CODES:
        raise VisionError("arg", f"unknown interpolation '{interp_name}'")
    if w <= 0 or h <= 0:
        raise VisionError("arg", "resize width and height must be > 0")
    out = cv2.resize(img, (w, h), interpolation=_INTERP_CODES[interp_name])
    return _store(state, out)


def image_crop(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    ih, iw = img.shape[:2]
    x = int(params.get("x", 0))
    y = int(params.get("y", 0))
    w = int(params.get("width", 0))
    h = int(params.get("height", 0))
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > iw or y + h > ih:
        raise VisionError("bounds", f"crop ({x},{y},{w},{h}) out of bounds for {iw}x{ih}")
    return _store(state, img[y : y + h, x : x + w].copy())


def image_rotate(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    angle = float(params.get("angle", 0.0))
    scale = float(params.get("scale", 1.0))
    expand = bool(params.get("expand", False))
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, scale)
    out_w, out_h = w, h
    if expand:
        cos_a = abs(mat[0, 0])
        sin_a = abs(mat[0, 1])
        out_w = int((h * sin_a) + (w * cos_a))
        out_h = int((h * cos_a) + (w * sin_a))
        mat[0, 2] += (out_w / 2.0) - center[0]
        mat[1, 2] += (out_h / 2.0) - center[1]
    out = cv2.warpAffine(img, mat, (out_w, out_h))
    return _store(state, out)


def image_flip(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    mode = str(params.get("mode", "horizontal")).lower()
    code = {"horizontal": 1, "h": 1, "vertical": 0, "v": 0, "both": -1}.get(mode)
    if code is None:
        raise VisionError("arg", f"unknown flip mode '{mode}'; use horizontal, vertical, or both")
    return _store(state, cv2.flip(img, code))


def image_pad(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    top = int(params.get("top", 0))
    bottom = int(params.get("bottom", 0))
    left = int(params.get("left", 0))
    right = int(params.get("right", 0))
    border_name = str(params.get("border", "constant")).lower()
    border_map = {
        "constant": cv2.BORDER_CONSTANT,
        "reflect": cv2.BORDER_REFLECT_101,
        "replicate": cv2.BORDER_REPLICATE,
        "wrap": cv2.BORDER_WRAP,
    }
    btype = border_map.get(border_name, cv2.BORDER_CONSTANT)
    c = 1 if img.ndim == 2 else img.shape[2]
    val = _as_color(params.get("color", [0, 0, 0]), c)
    out = cv2.copyMakeBorder(img, top, bottom, left, right, btype, value=val)
    return _store(state, out)


def image_convert_color(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    space = str(params.get("conversion", "bgr2gray")).lower()
    if space not in _COLOR_CODES:
        raise VisionError("arg", f"unsupported color conversion '{space}'")
    try:
        out = cv2.cvtColor(img, _COLOR_CODES[space])
    except cv2.error as exc:
        raise VisionError("cv", f"color conversion '{space}' failed: {exc}") from exc
    return _store(state, out)


def image_split(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    channels = cv2.split(img)
    return {"channels": [_store(state, ch) for ch in channels]}


def image_merge(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    ids = params.get("image_ids", [])
    if not isinstance(ids, list) or len(ids) not in (1, 3, 4):
        raise VisionError("arg", "merge requires 1, 3, or 4 single-channel image IDs")
    planes = [state.images.get(int(i)) for i in ids]
    for p in planes:
        if p.ndim != 2:
            raise VisionError("arg", "merge expects single-channel grayscale images")
    out = cv2.merge(planes)
    return _store(state, out)


def image_blend(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    a = require_image(state, params, "image_a")
    b = require_image(state, params, "image_b")
    if a.shape != b.shape or a.dtype != b.dtype:
        raise VisionError("arg", f"blend shape/dtype mismatch: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
    alpha = float(params.get("alpha", 0.5))
    beta = float(params.get("beta", 1.0 - alpha))
    gamma = float(params.get("gamma", 0.0))
    out = cv2.addWeighted(a, alpha, b, beta, gamma)
    return _store(state, out)


def image_draw_rect(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    out = img.copy() if params.get("copy", True) else img
    c = 1 if out.ndim == 2 else out.shape[2]
    x, y = int(params.get("x", 0)), int(params.get("y", 0))
    w, h = int(params.get("width", 10)), int(params.get("height", 10))
    color = _as_color(params.get("color", [0, 255, 0]), c)
    thickness = int(params.get("thickness", 2))
    cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    return _store(state, out) if params.get("copy", True) else image_meta(int(params["image_id"]), out)


def image_draw_circle(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    out = img.copy() if params.get("copy", True) else img
    c = 1 if out.ndim == 2 else out.shape[2]
    cx, cy = int(params.get("cx", 0)), int(params.get("cy", 0))
    radius = int(params.get("radius", 10))
    color = _as_color(params.get("color", [0, 255, 0]), c)
    thickness = int(params.get("thickness", 2))
    cv2.circle(out, (cx, cy), radius, color, thickness)
    return _store(state, out) if params.get("copy", True) else image_meta(int(params["image_id"]), out)


def image_draw_line(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    out = img.copy() if params.get("copy", True) else img
    c = 1 if out.ndim == 2 else out.shape[2]
    p1 = (int(params.get("x1", 0)), int(params.get("y1", 0)))
    p2 = (int(params.get("x2", 0)), int(params.get("y2", 0)))
    color = _as_color(params.get("color", [0, 255, 0]), c)
    thickness = int(params.get("thickness", 2))
    cv2.line(out, p1, p2, color, thickness, cv2.LINE_AA)
    return _store(state, out) if params.get("copy", True) else image_meta(int(params["image_id"]), out)


def image_draw_polygon(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    out = img.copy() if params.get("copy", True) else img
    c = 1 if out.ndim == 2 else out.shape[2]
    pts_raw = params.get("points", [])
    if len(pts_raw) < 2:
        raise VisionError("arg", "polygon requires at least 2 points")
    pts = np.array([[int(p[0]), int(p[1])] for p in pts_raw], dtype=np.int32)
    color = _as_color(params.get("color", [0, 255, 0]), c)
    thickness = int(params.get("thickness", 2))
    closed = bool(params.get("closed", True))
    if thickness < 0 and closed:
        cv2.fillPoly(out, [pts], color)
    else:
        cv2.polylines(out, [pts], closed, color, max(1, thickness), cv2.LINE_AA)
    return _store(state, out) if params.get("copy", True) else image_meta(int(params["image_id"]), out)


def image_draw_text(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    out = img.copy() if params.get("copy", True) else img
    c = 1 if out.ndim == 2 else out.shape[2]
    text = str(params.get("text", ""))
    x, y = int(params.get("x", 10)), int(params.get("y", 30))
    scale = float(params.get("scale", 0.7))
    color = _as_color(params.get("color", [255, 255, 255]), c)
    thickness = int(params.get("thickness", 2))
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
    return _store(state, out) if params.get("copy", True) else image_meta(int(params["image_id"]), out)


def image_stats(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    mean, stddev = cv2.meanStdDev(img)
    c = 1 if img.ndim == 2 else img.shape[2]
    h, w = img.shape[:2]
    return {
        "width": int(w),
        "height": int(h),
        "channels": int(c),
        "min": float(np.min(img)),
        "max": float(np.max(img)),
        "mean": [float(mean[i, 0]) for i in range(c)],
        "stddev": [float(stddev[i, 0]) for i in range(c)],
    }


def image_histogram(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    channel = int(params.get("channel", 0))
    bins = max(2, min(256, int(params.get("bins", 256))))
    if img.ndim == 2:
        src = img
    else:
        if channel < 0 or channel >= img.shape[2]:
            raise VisionError("bounds", f"channel {channel} out of range")
        src = img[:, :, channel]
    hist = cv2.calcHist([src], [0], None, [bins], [0, 256]).flatten()
    return {"channel": channel, "bins": bins, "counts": [int(x) for x in hist]}


def image_psnr(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    a = require_image(state, params, "image_a")
    b = require_image(state, params, "image_b")
    if a.shape != b.shape:
        raise VisionError("arg", "images must have the same dimensions for PSNR")
    val = float(cv2.PSNR(a, b))
    if np.isinf(val):
        val = 100.0
    return {"psnr": val, "identical": bool(np.array_equal(a, b))}


def image_ssim(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    a = require_image(state, params, "image_a")
    b = require_image(state, params, "image_b")
    if a.shape != b.shape:
        raise VisionError("arg", "images must have the same dimensions for SSIM")
    ga = a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = b if b.ndim == 2 else cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    fa = ga.astype(np.float64)
    fb = gb.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = cv2.GaussianBlur(fa, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(fb, (11, 11), 1.5)
    sigma_a2 = cv2.GaussianBlur(fa * fa, (11, 11), 1.5) - mu_a * mu_a
    sigma_b2 = cv2.GaussianBlur(fb * fb, (11, 11), 1.5) - mu_b * mu_b
    sigma_ab = cv2.GaussianBlur(fa * fb, (11, 11), 1.5) - mu_a * mu_b
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a2 + sigma_b2 + c2)
    score = float(np.mean(num / den))
    return {"ssim": score}


OPS = {
    "image.load": image_load,
    "image.save": image_save,
    "image.create": image_create,
    "image.clone": image_clone,
    "image.release": image_release,
    "image.release_all": image_release_all,
    "image.info": image_info,
    "image.get_pixel": image_get_pixel,
    "image.set_pixel": image_set_pixel,
    "image.resize": image_resize,
    "image.crop": image_crop,
    "image.rotate": image_rotate,
    "image.flip": image_flip,
    "image.pad": image_pad,
    "image.convert_color": image_convert_color,
    "image.split": image_split,
    "image.merge": image_merge,
    "image.blend": image_blend,
    "image.draw_rect": image_draw_rect,
    "image.draw_circle": image_draw_circle,
    "image.draw_line": image_draw_line,
    "image.draw_polygon": image_draw_polygon,
    "image.draw_text": image_draw_text,
    "image.stats": image_stats,
    "image.histogram": image_histogram,
    "image.psnr": image_psnr,
    "image.ssim": image_ssim,
}
