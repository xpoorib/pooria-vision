#!/usr/bin/env python3
"""Reproducible benchmark suite for POORIA Vision operations (CPU)."""
from __future__ import annotations

import os
import platform
import statistics
import sys
import time

sys.path.insert(0, os.path.abspath("backend"))

import cv2
import onnxruntime as ort

from pooria_vision_engine.protocol import EngineState
from pooria_vision_engine.server import handle_request

FIX = os.path.abspath("tests/fixtures")


def bench(state: EngineState, label: str, op: str, params: dict, iters: int = 30) -> dict:
    # Warm-up
    r = handle_request(state, {"id": 0, "op": op, "params": params})
    if not r["ok"]:
        raise RuntimeError(f"Benchmark '{label}' failed: {r['error']}")
    times_ms = []
    cleanup_ids = []
    for i in range(iters):
        t0 = time.perf_counter()
        res = handle_request(state, {"id": i + 1, "op": op, "params": params})
        dt = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt)
        if res["ok"] and isinstance(res["result"], dict) and "id" in res["result"] and op.startswith(("image.", "filter.", "segment.", "geometry.four_point")):
            if op != "image.info":
                cleanup_ids.append(res["result"]["id"])
    for hid in cleanup_ids:
        state.images.remove(hid)
    med = statistics.median(times_ms)
    mean = statistics.mean(times_ms)
    fps = 1000.0 / med if med > 0 else 0.0
    print(f"{label:32s}  median={med:7.2f} ms  mean={mean:7.2f} ms  est={fps:8.1f} ops/s  (n={iters})")
    return {"label": label, "median_ms": med, "mean_ms": mean, "ops_per_sec": fps, "iters": iters}


def main() -> int:
    state = EngineState()
    print(f"POORIA Vision Benchmark")
    print(f"Platform: {platform.platform()} | Python: {platform.python_version()} | OpenCV: {cv2.__version__} | ORT: {ort.__version__}")
    print(f"Providers: {ort.get_available_providers()}")
    print("-" * 88)

    scene = handle_request(state, {"id": 0, "op": "image.load", "params": {"path": os.path.join(FIX, "scene.png")}})["result"]["id"]
    shifted = handle_request(state, {"id": 0, "op": "image.load", "params": {"path": os.path.join(FIX, "scene_shifted.png")}})["result"]["id"]
    doc = handle_request(state, {"id": 0, "op": "image.load", "params": {"path": os.path.join(FIX, "document.png")}})["result"]["id"]
    aruco = handle_request(state, {"id": 0, "op": "image.load", "params": {"path": os.path.join(FIX, "aruco.png")}})["result"]["id"]
    qr = handle_request(state, {"id": 0, "op": "image.load", "params": {"path": os.path.join(FIX, "qr.png")}})["result"]["id"]
    mdl = handle_request(state, {"id": 0, "op": "inference.load", "params": {"model_path": os.path.join(FIX, "tiny_det.onnx"), "device": "cpu"}})["result"]["id"]

    bench(state, "image.resize (640x480->320x240)", "image.resize", {"image_id": scene, "width": 320, "height": 240}, 50)
    bench(state, "image.convert_color (bgr2gray)", "image.convert_color", {"image_id": scene, "conversion": "bgr2gray"}, 50)
    bench(state, "filter.gaussian_blur (k=5)", "filter.gaussian_blur", {"image_id": scene, "ksize": 5, "sigma": 1.2}, 50)
    bench(state, "filter.canny (50, 150)", "filter.canny", {"image_id": scene, "low": 50, "high": 150}, 40)
    bench(state, "filter.sobel (magnitude)", "filter.sobel", {"image_id": scene, "dx": 1, "dy": 1, "ksize": 3}, 40)
    bench(state, "segment.otsu (640x480)", "segment.otsu", {"image_id": scene, "invert": False}, 40)
    bench(state, "feature.detect (ORB 500)", "feature.detect", {"image_id": scene, "algorithm": "orb", "max_features": 500}, 25)
    bench(state, "feature.match (ORB)", "feature.match", {"image_a": scene, "image_b": shifted, "algorithm": "orb"}, 15)
    bench(state, "feature.optical_flow_sparse", "feature.optical_flow_sparse", {"prev_image": scene, "curr_image": shifted, "max_points": 100}, 20)
    bench(state, "geometry.detect_document_quad", "geometry.detect_document_quad", {"image_id": doc, "min_area_ratio": 0.1}, 25)
    bench(state, "geometry.detect_markers (4x4_50)", "geometry.detect_markers", {"image_id": aruco, "dictionary": "4x4_50"}, 25)
    bench(state, "scan.qr_decode", "scan.qr_decode", {"image_id": qr}, 20)
    bench(state, "detect.faces (Haar frontal)", "detect.faces", {"image_id": scene}, 10)
    bench(state, "inference.run (tiny_det.onnx)", "inference.run", {"model_id": mdl, "image_id": scene, "width": 64, "height": 64}, 50)

    state.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
