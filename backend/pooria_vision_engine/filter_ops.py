"""Image filtering, custom convolution, morphological ops, and edge detection."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .protocol import EngineState, VisionError, image_meta, require_image


def _store(state: EngineState, img: np.ndarray) -> dict[str, Any]:
    return image_meta(state.images.put(img), img)


def _odd(k: int, minimum: int = 1) -> int:
    k = max(minimum, int(k))
    return k if k % 2 == 1 else k + 1


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def filter_blur(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    ksize = max(1, int(params.get("ksize", 5)))
    return _store(state, cv2.blur(img, (ksize, ksize)))


def filter_gaussian_blur(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    ksize = _odd(int(params.get("ksize", 5)))
    sigma = float(params.get("sigma", 0.0))
    return _store(state, cv2.GaussianBlur(img, (ksize, ksize), sigma))


def filter_median_blur(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    ksize = _odd(int(params.get("ksize", 5)), 3)
    return _store(state, cv2.medianBlur(img, ksize))


def filter_bilateral(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    d = int(params.get("d", 9))
    sigma_color = float(params.get("sigma_color", 75.0))
    sigma_space = float(params.get("sigma_space", 75.0))
    return _store(state, cv2.bilateralFilter(img, d, sigma_color, sigma_space))


def filter_convolve(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    kernel_raw = params.get("kernel")
    if not isinstance(kernel_raw, list) or not kernel_raw or not isinstance(kernel_raw[0], list):
        raise VisionError("arg", "kernel must be a non-empty 2D list of numbers")
    kernel = np.array(kernel_raw, dtype=np.float32)
    if kernel.ndim != 2 or kernel.shape[0] < 1 or kernel.shape[1] < 1:
        raise VisionError("arg", "kernel must be a valid 2D matrix")
    if bool(params.get("normalize", False)):
        s = float(np.sum(kernel))
        if abs(s) > 1e-8:
            kernel = kernel / s
    out = cv2.filter2D(img, -1, kernel)
    return _store(state, out)


def filter_sharpen(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    strength = float(params.get("strength", 1.0))
    kernel = np.array(
        [[0.0, -strength, 0.0], [-strength, 1.0 + 4.0 * strength, -strength], [0.0, -strength, 0.0]],
        dtype=np.float32,
    )
    return _store(state, cv2.filter2D(img, -1, kernel))


def filter_emboss(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
    return _store(state, cv2.filter2D(img, -1, kernel))


def filter_morph(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    op_name = str(params.get("op", "open")).lower()
    ksize = max(1, int(params.get("ksize", 5)))
    iterations = max(1, int(params.get("iterations", 1)))
    shape_name = str(params.get("shape", "rect")).lower()
    shapes = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}
    kernel = cv2.getStructuringElement(shapes.get(shape_name, cv2.MORPH_RECT), (ksize, ksize))
    if op_name == "erode":
        out = cv2.erode(img, kernel, iterations=iterations)
    elif op_name == "dilate":
        out = cv2.dilate(img, kernel, iterations=iterations)
    else:
        ops = {
            "open": cv2.MORPH_OPEN,
            "close": cv2.MORPH_CLOSE,
            "gradient": cv2.MORPH_GRADIENT,
            "tophat": cv2.MORPH_TOPHAT,
            "blackhat": cv2.MORPH_BLACKHAT,
        }
        if op_name not in ops:
            raise VisionError("arg", f"unknown morphological op '{op_name}'")
        out = cv2.morphologyEx(img, ops[op_name], kernel, iterations=iterations)
    return _store(state, out)


def filter_sobel(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _gray(require_image(state, params))
    dx = int(params.get("dx", 1))
    dy = int(params.get("dy", 0))
    ksize = _odd(int(params.get("ksize", 3)), 1)
    if dx == 1 and dy == 1 and bool(params.get("magnitude", True)):
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=ksize)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=ksize)
        mag = cv2.magnitude(gx, gy)
        out = np.clip(mag, 0, 255).astype(np.uint8)
    else:
        grad = cv2.Sobel(img, cv2.CV_32F, dx, dy, ksize=ksize)
        out = cv2.convertScaleAbs(grad)
    return _store(state, out)


def filter_scharr(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _gray(require_image(state, params))
    dx = int(params.get("dx", 1))
    dy = int(params.get("dy", 0))
    if dx == 1 and dy == 1:
        gx = cv2.Scharr(img, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(img, cv2.CV_32F, 0, 1)
        out = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)
    else:
        out = cv2.convertScaleAbs(cv2.Scharr(img, cv2.CV_32F, dx, dy))
    return _store(state, out)


def filter_laplacian(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _gray(require_image(state, params))
    ksize = _odd(int(params.get("ksize", 3)), 1)
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=ksize)
    return _store(state, cv2.convertScaleAbs(lap))


def filter_canny(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _gray(require_image(state, params))
    low = float(params.get("low", 50.0))
    high = float(params.get("high", 150.0))
    aperture = _odd(int(params.get("aperture", 3)), 3)
    aperture = min(7, aperture)
    edges = cv2.Canny(img, low, high, apertureSize=aperture)
    return _store(state, edges)


def filter_auto_canny(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _gray(require_image(state, params))
    sigma = float(params.get("sigma", 0.33))
    med = float(np.median(img))
    low = int(max(0, (1.0 - sigma) * med))
    high = int(min(255, (1.0 + sigma) * med))
    edges = cv2.Canny(img, low, high)
    meta = _store(state, edges)
    meta["low"] = low
    meta["high"] = high
    return meta


OPS = {
    "filter.blur": filter_blur,
    "filter.gaussian_blur": filter_gaussian_blur,
    "filter.median_blur": filter_median_blur,
    "filter.bilateral": filter_bilateral,
    "filter.convolve": filter_convolve,
    "filter.sharpen": filter_sharpen,
    "filter.emboss": filter_emboss,
    "filter.morph": filter_morph,
    "filter.sobel": filter_sobel,
    "filter.scharr": filter_scharr,
    "filter.laplacian": filter_laplacian,
    "filter.canny": filter_canny,
    "filter.auto_canny": filter_auto_canny,
}
