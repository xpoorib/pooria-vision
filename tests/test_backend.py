#!/usr/bin/env python3
"""Comprehensive real integration test suite for the POORIA Vision OpenCV/ONNX backend."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath("backend"))

from pooria_vision_engine.protocol import EngineState
from pooria_vision_engine.server import handle_request

FIX = os.path.abspath("tests/fixtures")


class TestPooriaVisionBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.state = EngineState()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.state.shutdown()
        self.tmp.cleanup()

    def call(self, op: str, params: dict | None = None) -> dict:
        resp = handle_request(self.state, {"id": 1, "op": op, "params": params or {}})
        self.assertTrue(resp["ok"], f"{op} failed: {resp.get('error')}")
        return resp["result"]

    def call_err(self, op: str, params: dict | None = None, want_kind: str | None = None) -> dict:
        resp = handle_request(self.state, {"id": 1, "op": op, "params": params or {}})
        self.assertFalse(resp["ok"], f"{op} unexpectedly succeeded")
        if want_kind:
            self.assertEqual(resp["error"]["kind"], want_kind, resp["error"])
        return resp["error"]

    def test_status_privacy_and_device(self) -> None:
        st = self.call("vision.status")
        self.assertTrue(st["local_only"])
        self.assertFalse(st["allow_identity"])
        self.assertIn("opencv_version", st)
        self.call_err("image.load", {"path": "https://example.com/a.jpg"}, want_kind="privacy")
        self.call_err("camera.open_video", {"path": "rtsp://example.com/cam"}, want_kind="privacy")
        dev = self.call("vision.set_device", {"device": "cpu"})
        self.assertIn("CPUExecutionProvider", dev["active_ort_providers"])
        dev_auto = self.call("vision.set_device", {"device": "auto"})
        self.assertTrue(len(dev_auto["active_ort_providers"]) >= 1)

    def test_image_core_ops(self) -> None:
        img = self.call("image.load", {"path": os.path.join(FIX, "scene.png")})
        self.assertEqual((img["width"], img["height"], img["channels"]), (640, 480, 3))
        px = self.call("image.get_pixel", {"image_id": img["id"], "x": 100, "y": 100})
        self.assertEqual(len(px["values"]), 3)
        self.call("image.set_pixel", {"image_id": img["id"], "x": 1, "y": 1, "values": [12, 34, 56]})
        self.assertEqual(self.call("image.get_pixel", {"image_id": img["id"], "x": 1, "y": 1})["values"], [12, 34, 56])

        resized = self.call("image.resize", {"image_id": img["id"], "width": 320, "height": 240, "interpolation": "area"})
        self.assertEqual((resized["width"], resized["height"]), (320, 240))
        cropped = self.call("image.crop", {"image_id": img["id"], "x": 10, "y": 20, "width": 100, "height": 80})
        self.assertEqual((cropped["width"], cropped["height"]), (100, 80))
        rot = self.call("image.rotate", {"image_id": cropped["id"], "angle": 45.0, "expand": True})
        self.assertGreater(rot["width"], 100)
        flipped = self.call("image.flip", {"image_id": cropped["id"], "mode": "both"})
        self.assertEqual((flipped["width"], flipped["height"]), (100, 80))
        padded = self.call("image.pad", {"image_id": cropped["id"], "top": 5, "bottom": 5, "left": 5, "right": 5, "color": [0, 0, 0]})
        self.assertEqual((padded["width"], padded["height"]), (110, 90))

        for conv in ("bgr2gray", "bgr2rgb", "bgr2hsv", "bgr2lab", "bgr2ycrcb", "bgr2rgba"):
            c_img = self.call("image.convert_color", {"image_id": resized["id"], "conversion": conv})
            self.assertGreater(c_img["id"], 0)

        split = self.call("image.split", {"image_id": resized["id"]})
        self.assertEqual(len(split["channels"]), 3)
        merged = self.call("image.merge", {"image_ids": [c["id"] for c in split["channels"]]})
        psnr = self.call("image.psnr", {"image_a": resized["id"], "image_b": merged["id"]})
        self.assertTrue(psnr["identical"])
        ssim = self.call("image.ssim", {"image_a": resized["id"], "image_b": merged["id"]})
        self.assertAlmostEqual(ssim["ssim"], 1.0, places=4)

        drawn = self.call("image.draw_rect", {"image_id": resized["id"], "x": 10, "y": 10, "width": 40, "height": 40, "color": [0, 255, 0], "thickness": 2})
        drawn = self.call("image.draw_circle", {"image_id": drawn["id"], "cx": 80, "cy": 80, "radius": 20, "color": [255, 0, 0], "thickness": -1})
        drawn = self.call("image.draw_line", {"image_id": drawn["id"], "x1": 0, "y1": 0, "x2": 100, "y2": 100, "color": [0, 0, 255], "thickness": 2})
        drawn = self.call("image.draw_polygon", {"image_id": drawn["id"], "points": [[10, 10], [50, 20], [40, 60]], "color": [255, 255, 0], "thickness": 2})
        drawn = self.call("image.draw_text", {"image_id": drawn["id"], "text": "TEST", "x": 10, "y": 200, "scale": 0.6})
        out_path = os.path.join(self.tmp.name, "out.jpg")
        saved = self.call("image.save", {"image_id": drawn["id"], "path": out_path, "quality": 90})
        self.assertTrue(saved["saved"])
        self.assertGreater(saved["bytes"], 1000)
        stats = self.call("image.stats", {"image_id": drawn["id"]})
        self.assertEqual(len(stats["mean"]), 3)
        hist = self.call("image.histogram", {"image_id": drawn["id"], "channel": 0, "bins": 16})
        self.assertEqual(sum(hist["counts"]), 320 * 240)
        self.call_err("image.crop", {"image_id": resized["id"], "x": 500, "y": 500, "width": 10, "height": 10}, want_kind="bounds")

    def test_filters_and_segmentation(self) -> None:
        img = self.call("image.load", {"path": os.path.join(FIX, "scene.png")})
        small = self.call("image.resize", {"image_id": img["id"], "width": 160, "height": 120})
        for op, p in [
            ("filter.blur", {"image_id": small["id"], "ksize": 3}),
            ("filter.gaussian_blur", {"image_id": small["id"], "ksize": 5, "sigma": 1.0}),
            ("filter.median_blur", {"image_id": small["id"], "ksize": 3}),
            ("filter.bilateral", {"image_id": small["id"], "d": 5}),
            ("filter.convolve", {"image_id": small["id"], "kernel": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]}),
            ("filter.sharpen", {"image_id": small["id"], "strength": 0.8}),
            ("filter.emboss", {"image_id": small["id"]}),
            ("filter.morph", {"image_id": small["id"], "op": "open", "ksize": 3}),
            ("filter.sobel", {"image_id": small["id"], "dx": 1, "dy": 1, "ksize": 3}),
            ("filter.scharr", {"image_id": small["id"], "dx": 1, "dy": 1}),
            ("filter.laplacian", {"image_id": small["id"], "ksize": 3}),
            ("filter.canny", {"image_id": small["id"], "low": 50, "high": 150}),
            ("filter.auto_canny", {"image_id": small["id"], "sigma": 0.33}),
        ]:
            res = self.call(op, p)
            self.assertEqual((res["width"], res["height"]), (160, 120))

        otsu = self.call("segment.otsu", {"image_id": small["id"], "invert": False})
        self.assertGreater(otsu["threshold"], 0)
        self.call("segment.threshold", {"image_id": small["id"], "thresh": 128, "mode": "binary"})
        self.call("segment.adaptive", {"image_id": small["id"], "method": "gaussian", "block_size": 11, "c": 2.0})
        mask = self.call("segment.in_range", {"image_id": small["id"], "lower": [0, 0, 0], "upper": [255, 255, 255]})
        self.assertEqual(mask["ratio"], 1.0)
        cc = self.call("segment.connected_components", {"image_id": otsu["id"], "min_area": 10})
        self.assertGreaterEqual(cc["count"], 1)
        cnts = self.call("segment.contours", {"image_id": otsu["id"], "min_area": 10, "approx_epsilon": 0.02})
        self.assertGreaterEqual(cnts["count"], 1)
        km = self.call("segment.kmeans", {"image_id": small["id"], "k": 3, "attempts": 2})
        self.assertEqual(len(km["centers"]), 3)
        gc = self.call("segment.grabcut", {"image_id": small["id"], "x": 10, "y": 10, "width": 120, "height": 90, "iterations": 2})
        self.assertIn("foreground_ratio", gc)
        ws = self.call("segment.watershed", {"image_id": small["id"], "dist_ratio": 0.4})
        self.assertIn("regions", ws)
        applied = self.call("segment.mask_apply", {"image_id": small["id"], "mask_id": otsu["id"]})
        self.assertEqual(applied["channels"], 3)

    def test_features_flow_motion_and_tracking(self) -> None:
        f1 = self.call("image.load", {"path": os.path.join(FIX, "scene.png")})
        f2 = self.call("image.load", {"path": os.path.join(FIX, "scene_shifted.png")})
        for algo in ("orb", "sift", "fast", "shi_tomasi"):
            det = self.call("feature.detect", {"image_id": f1["id"], "algorithm": algo, "max_features": 200})
            self.assertGreater(det["count"], 10, f"expected keypoints for {algo}")
        matched = self.call("feature.match", {"image_a": f1["id"], "image_b": f2["id"], "algorithm": "orb", "ratio": 0.75})
        self.assertGreater(matched["match_count"], 10)
        hom = self.call("feature.homography", {"matches": matched["matches"], "ransac_threshold": 5.0})
        self.assertTrue(hom["found"])
        self.assertGreater(hom["inliers"], 8)

        lk = self.call("feature.optical_flow_sparse", {"prev_image": f1["id"], "curr_image": f2["id"], "max_points": 80})
        self.assertGreater(lk["count"], 10)
        self.assertAlmostEqual(lk["mean_dy"], 6.0, delta=3.0)

        dense = self.call("feature.optical_flow_dense", {"prev_image": f1["id"], "curr_image": f2["id"], "visualize": True})
        self.assertGreater(dense["mean_magnitude"], 1.0)
        self.assertIn("flow_image", dense)

        sub = self.call("feature.bg_subtractor_create", {"method": "mog2", "history": 10})
        self.call("feature.bg_subtractor_apply", {"subtractor_id": sub["id"], "image_id": f1["id"], "min_area": 50})
        m2 = self.call("feature.bg_subtractor_apply", {"subtractor_id": sub["id"], "image_id": f2["id"], "min_area": 50})
        self.assertGreater(m2["motion_ratio"], 0.0)
        self.call("feature.bg_subtractor_release", {"subtractor_id": sub["id"]})

        mot = self.call("feature.motion_detect", {"prev_image": f1["id"], "curr_image": f2["id"], "threshold": 25.0, "min_area": 100.0})
        self.assertTrue(mot["detected"])

        tpl = self.call("image.crop", {"image_id": f1["id"], "x": 60, "y": 70, "width": 80, "height": 80})
        tm = self.call("feature.template_match", {"image_id": f1["id"], "template_id": tpl["id"]})
        self.assertAlmostEqual(tm["score"], 1.0, places=3)
        self.assertEqual((tm["x"], tm["y"]), (60, 70))

        trk = self.call("feature.tracker_create", {"image_id": f1["id"], "algorithm": "kcf", "bbox": [60, 70, 120, 120]})
        upd = self.call("feature.tracker_update", {"tracker_id": trk["id"], "image_id": f2["id"]})
        self.assertTrue(upd["ok"])
        self.call("feature.tracker_release", {"tracker_id": trk["id"]})

        iou_t = self.call("feature.iou_tracker_create", {"iou_threshold": 0.3, "max_age": 3})
        t1 = self.call("feature.iou_tracker_update", {"tracker_id": iou_t["id"], "detections": [{"x": 10, "y": 10, "width": 50, "height": 50, "label": "box"}]})
        t2 = self.call("feature.iou_tracker_update", {"tracker_id": iou_t["id"], "detections": [{"x": 14, "y": 12, "width": 50, "height": 50, "label": "box"}]})
        self.assertEqual(t1["tracks"][0]["track_id"], t2["tracks"][0]["track_id"])
        self.assertEqual(t2["tracks"][0]["hits"], 2)

    def test_video_and_calibration(self) -> None:
        vpath = os.path.join(FIX, "motion_video.avi")
        cap = self.call("camera.open_video", {"path": vpath})
        self.assertEqual((cap["width"], cap["height"]), (320, 240))
        r1 = self.call("camera.read", {"capture_id": cap["id"]})
        self.assertTrue(r1["ok"])
        self.call("camera.seek", {"capture_id": cap["id"], "frame_index": 5})
        r5 = self.call("camera.read", {"capture_id": cap["id"]})
        self.assertTrue(r5["ok"])
        self.call("camera.release", {"capture_id": cap["id"]})

        out_avi = os.path.join(self.tmp.name, "out.avi")
        w = self.call("writer.open", {"path": out_avi, "width": 320, "height": 240, "fps": 10.0, "codec": "MJPG"})
        self.call("writer.write", {"writer_id": w["id"], "image_id": r1["image"]["id"]})
        self.call("writer.release", {"writer_id": w["id"]})
        self.assertGreater(os.path.getsize(out_avi), 100)

        cids = [self.call("image.load", {"path": os.path.join(FIX, f"chess_{i}.png")})["id"] for i in range(4)]
        cal = self.call("camera.calibrate_chessboard", {"image_ids": cids, "cols": 9, "rows": 6, "square_size": 0.025})
        self.assertTrue(cal["calibrated"])
        self.assertGreaterEqual(cal["views_used"], 3)
        cpath = os.path.join(self.tmp.name, "calib.json")
        self.call("camera.calibration_save", {"calibration_id": cal["id"], "path": cpath})
        loaded = self.call("camera.calibration_load", {"path": cpath})
        self.assertEqual(len(loaded["camera_matrix"]), 3)
        und = self.call("camera.undistort", {"image_id": cids[0], "calibration_id": loaded["id"]})
        self.assertEqual((und["width"], und["height"]), (640, 480))

        # ArUco + pose via solvePnP
        ar_img = self.call("image.load", {"path": os.path.join(FIX, "aruco.png")})
        ar = self.call("geometry.detect_markers", {"image_id": ar_img["id"], "dictionary": "4x4_50"})
        self.assertEqual(sorted(m["id"] for m in ar["markers"]), [7, 19])
        pose = self.call("geometry.estimate_marker_pose", {
            "corners": ar["markers"][0]["corners"],
            "marker_length": 0.05,
            "calibration_id": loaded["id"],
        })
        self.assertTrue(pose["ok"])
        self.assertEqual(len(pose["tvec"]), 3)

    def test_document_qr_and_offline_ocr(self) -> None:
        doc = self.call("image.load", {"path": os.path.join(FIX, "document.png")})
        quad = self.call("geometry.detect_document_quad", {"image_id": doc["id"], "min_area_ratio": 0.1})
        self.assertTrue(quad["found"])
        rect = self.call("geometry.four_point_transform", {"image_id": doc["id"], "points": quad["points"]})
        self.assertGreater(rect["width"], 200)
        self.assertGreater(rect["height"], 200)

        qr_gen = self.call("scan.qr_generate", {"data": "HELLO-POORIA", "box_size": 8, "border": 4})
        qr_dec = self.call("scan.qr_decode", {"image_id": qr_gen["id"]})
        self.assertEqual(qr_dec["count"], 1)
        self.assertEqual(qr_dec["codes"][0]["data"], "HELLO-POORIA")

        ocr_img = self.call("image.load", {"path": os.path.join(FIX, "ocr_doc.png")})
        ocr = self.call("scan.ocr_text", {"image_id": ocr_img["id"], "min_score": 0.3})
        self.assertTrue(ocr["offline"])
        self.assertGreaterEqual(ocr["count"], 1)
        self.assertIn("POORIA", ocr["text"].upper())

    def test_detection_privacy_and_onnx_inference(self) -> None:
        scene = self.call("image.load", {"path": os.path.join(FIX, "scene.png")})
        faces = self.call("detect.faces", {"image_id": scene["id"]})
        self.assertFalse(faces["identity_recognition"])
        self.call_err("detect.faces", {"image_id": scene["id"], "identify": True}, want_kind="privacy")

        self.call_err("detect.objects", {"image_id": scene["id"], "method": "onnx", "model_path": "nonexistent.onnx"}, want_kind="io")
        dets = self.call("detect.objects", {
            "image_id": scene["id"],
            "method": "onnx",
            "model_path": os.path.join(FIX, "tiny_det.onnx"),
            "confidence": 0.3,
            "labels": ["box", "circle"],
        })
        self.assertEqual(dets["method"], "onnxruntime")
        self.assertGreaterEqual(dets["count"], 1)

        mdl = self.call("inference.load", {"model_path": os.path.join(FIX, "tiny_det.onnx"), "device": "cpu"})
        res = self.call("inference.run", {"model_id": mdl["id"], "image_id": scene["id"], "width": 64, "height": 64})
        self.assertEqual(res["outputs"][0]["shape"], [1, 2, 6])
        self.call("inference.release", {"model_id": mdl["id"]})

        mask = self.call("image.load_mode" if False else "image.load", {"path": os.path.join(FIX, "hand_mask.png"), "mode": "gray"})
        hands = self.call("detect.hands", {"image_id": mask["id"], "method": "contour_heuristic", "is_mask": True, "min_area": 500})
        self.assertEqual(hands["method"], "contour_convexity_heuristic")
        self.assertFalse(hands["ml_landmarks"])
        self.assertGreaterEqual(hands["count"], 1)
        self.assertEqual(hands["hands"][0]["estimated_fingers"], 5)

        pose = self.call("detect.pose", {"image_id": scene["id"]})
        self.assertFalse(pose["available"])


if __name__ == "__main__":
    unittest.main()
