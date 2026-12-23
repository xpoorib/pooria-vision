"""Feature detection/matching, homography, optical flow, motion, and object tracking."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .protocol import EngineState, VisionError, image_meta, require_image


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _create_detector(name: str, max_features: int):
    algo = name.lower()
    if algo == "orb":
        return cv2.ORB_create(nfeatures=max_features), cv2.NORM_HAMMING, False
    if algo == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise VisionError("unsupported", "SIFT is not available in this OpenCV build")
        return cv2.SIFT_create(nfeatures=max_features), cv2.NORM_L2, True
    if algo == "akaze":
        if not hasattr(cv2, "AKAZE_create"):
            raise VisionError("unsupported", "AKAZE is not available in this OpenCV build (e.g. OpenCV 5 minimal wheel); use orb or sift")
        return cv2.AKAZE_create(), cv2.NORM_HAMMING, False
    if algo == "brisk":
        if not hasattr(cv2, "BRISK_create"):
            raise VisionError("unsupported", "BRISK is not available in this OpenCV build; use orb or sift")
        return cv2.BRISK_create(), cv2.NORM_HAMMING, False
    raise VisionError("arg", f"unknown feature algorithm '{name}'; use orb, sift, akaze, or brisk")


def feature_detect(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = _gray(require_image(state, params))
    algo = str(params.get("algorithm", "orb")).lower()
    max_features = max(1, int(params.get("max_features", 500)))
    if algo == "fast":
        fast = cv2.FastFeatureDetector_create(threshold=int(params.get("threshold", 20)))
        kps = fast.detect(img, None)[:max_features]
    elif algo in ("shi_tomasi", "good_features"):
        corners = cv2.goodFeaturesToTrack(
            img,
            maxCorners=max_features,
            qualityLevel=float(params.get("quality", 0.01)),
            minDistance=float(params.get("min_distance", 10.0)),
        )
        pts = [] if corners is None else [
            {"x": float(c[0][0]), "y": float(c[0][1]), "size": 1.0, "angle": 0.0, "response": 1.0}
            for c in corners
        ]
        return {"algorithm": algo, "count": len(pts), "keypoints": pts}
    else:
        detector, _, _ = _create_detector(algo, max_features)
        kps, _ = detector.detectAndCompute(img, None)
        kps = list(kps or [])[:max_features]
    pts = [
        {
            "x": float(k.pt[0]),
            "y": float(k.pt[1]),
            "size": float(k.size),
            "angle": float(k.angle),
            "response": float(k.response),
        }
        for k in kps
    ]
    return {"algorithm": algo, "count": len(pts), "keypoints": pts}


def feature_match(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img1 = _gray(require_image(state, params, "image_a"))
    img2 = _gray(require_image(state, params, "image_b"))
    algo = str(params.get("algorithm", "orb")).lower()
    max_features = max(10, int(params.get("max_features", 1000)))
    ratio = float(params.get("ratio", 0.75))
    max_matches = int(params.get("max_matches", 200))
    detector, norm, _ = _create_detector(algo, max_features)
    kp1, des1 = detector.detectAndCompute(img1, None)
    kp2, des2 = detector.detectAndCompute(img2, None)
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return {"algorithm": algo, "keypoints_a": len(kp1 or []), "keypoints_b": len(kp2 or []), "match_count": 0, "matches": []}
    matcher_type = str(params.get("matcher", "bf")).lower()
    if matcher_type == "flann" and algo == "sift":
        matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})
    else:
        matcher = cv2.BFMatcher(norm, crossCheck=False)
    raw = matcher.knnMatch(des1, des2, k=2)
    good = []
    for pair in raw:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    good.sort(key=lambda m: m.distance)
    out = [
        {
            "distance": float(m.distance),
            "x1": float(kp1[m.queryIdx].pt[0]),
            "y1": float(kp1[m.queryIdx].pt[1]),
            "x2": float(kp2[m.trainIdx].pt[0]),
            "y2": float(kp2[m.trainIdx].pt[1]),
        }
        for m in good[:max_matches]
    ]
    return {
        "algorithm": algo,
        "keypoints_a": len(kp1),
        "keypoints_b": len(kp2),
        "match_count": len(good),
        "matches": out,
    }


def feature_homography(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    matches = params.get("matches", [])
    if len(matches) < 4:
        return {"found": False, "inliers": 0, "matrix": [], "reason": "need at least 4 matches"}
    src_pts = np.float32([[m["x1"], m["y1"]] for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([[m["x2"], m["y2"]] for m in matches]).reshape(-1, 1, 2)
    thresh = float(params.get("ransac_threshold", 5.0))
    mat, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, thresh)
    if mat is None:
        return {"found": False, "inliers": 0, "matrix": []}
    inliers = int(np.sum(mask)) if mask is not None else 0
    return {
        "found": True,
        "inliers": inliers,
        "total": len(matches),
        "inlier_ratio": float(inliers / max(1, len(matches))),
        "matrix": [[float(v) for v in row] for row in mat],
    }


def optical_flow_sparse(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    prev = _gray(require_image(state, params, "prev_image"))
    curr = _gray(require_image(state, params, "curr_image"))
    pts_in = params.get("points")
    if pts_in:
        p0 = np.array([[[float(p[0]), float(p[1])]] for p in pts_in], dtype=np.float32)
    else:
        p0 = cv2.goodFeaturesToTrack(
            prev,
            maxCorners=int(params.get("max_points", 200)),
            qualityLevel=float(params.get("quality", 0.01)),
            minDistance=float(params.get("min_distance", 7.0)),
        )
    if p0 is None or len(p0) == 0:
        return {"count": 0, "tracks": [], "mean_dx": 0.0, "mean_dy": 0.0}
    win = int(params.get("win_size", 15))
    max_level = int(params.get("max_level", 2))
    p1, st, err = cv2.calcOpticalFlowPyrLK(prev, curr, p0, None, winSize=(win, win), maxLevel=max_level)
    tracks = []
    dxs, dys = [], []
    for i in range(len(p0)):
        ok = int(st[i, 0]) == 1
        x0, y0 = float(p0[i, 0, 0]), float(p0[i, 0, 1])
        x1, y1 = float(p1[i, 0, 0]), float(p1[i, 0, 1])
        dx, dy = x1 - x0, y1 - y0
        if ok:
            dxs.append(dx)
            dys.append(dy)
        tracks.append({
            "ok": ok,
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "dx": dx, "dy": dy,
            "error": float(err[i, 0]) if err is not None else 0.0,
        })
    return {
        "count": len(dxs),
        "mean_dx": float(np.mean(dxs)) if dxs else 0.0,
        "mean_dy": float(np.mean(dys)) if dys else 0.0,
        "tracks": tracks,
    }


def optical_flow_dense(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    prev = _gray(require_image(state, params, "prev_image"))
    curr = _gray(require_image(state, params, "curr_image"))
    flow = cv2.calcOpticalFlowFarneback(
        prev,
        curr,
        None,
        pyr_scale=float(params.get("pyr_scale", 0.5)),
        levels=int(params.get("levels", 3)),
        winsize=int(params.get("win_size", 15)),
        iterations=int(params.get("iterations", 3)),
        poly_n=int(params.get("poly_n", 5)),
        poly_sigma=float(params.get("poly_sigma", 1.2)),
        flags=0,
    )
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    result: dict[str, Any] = {
        "mean_dx": float(np.mean(flow[..., 0])),
        "mean_dy": float(np.mean(flow[..., 1])),
        "mean_magnitude": float(np.mean(mag)),
        "max_magnitude": float(np.max(mag)),
    }
    if bool(params.get("visualize", True)):
        hsv = np.zeros((prev.shape[0], prev.shape[1], 3), dtype=np.uint8)
        hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
        hsv[..., 1] = 255
        max_mag = float(np.max(mag))
        hsv[..., 2] = np.clip(mag * (255.0 / max_mag), 0, 255).astype(np.uint8) if max_mag > 1e-6 else 0
        vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        result["flow_image"] = image_meta(state.images.put(vis), vis)
    return result


def bg_subtractor_create(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    method = str(params.get("method", "mog2")).lower()
    history = int(params.get("history", 500))
    if method == "mog2":
        sub = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=float(params.get("var_threshold", 16.0)),
            detectShadows=bool(params.get("detect_shadows", True)),
        )
    elif method == "knn":
        sub = cv2.createBackgroundSubtractorKNN(
            history=history,
            dist2Threshold=float(params.get("dist_threshold", 400.0)),
            detectShadows=bool(params.get("detect_shadows", True)),
        )
    else:
        raise VisionError("arg", f"unknown background subtractor '{method}'; use mog2 or knn")
    hid = state.subtractors.put(sub)
    return {"id": hid, "method": method}


def bg_subtractor_apply(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    sub = state.subtractors.get(int(params["subtractor_id"]))
    img = require_image(state, params)
    lr = float(params.get("learning_rate", -1.0))
    mask = sub.apply(img, learningRate=lr)
    clean_mask = np.where(mask >= 200, 255, 0).astype(np.uint8)
    min_area = float(params.get("min_area", 200.0))
    cnts, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append({"x": int(x), "y": int(y), "width": int(w), "height": int(h), "area": area})
    meta = image_meta(state.images.put(clean_mask), clean_mask)
    meta["motion_ratio"] = float(cv2.countNonZero(clean_mask) / max(1, clean_mask.size))
    meta["boxes"] = boxes
    return meta


def bg_subtractor_release(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    removed = state.subtractors.remove(int(params.get("subtractor_id", -1))) is not None
    return {"released": removed}


def motion_detect(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    prev = _gray(require_image(state, params, "prev_image"))
    curr = _gray(require_image(state, params, "curr_image"))
    blur = int(params.get("blur", 5))
    if blur > 1:
        k = blur if blur % 2 == 1 else blur + 1
        prev = cv2.GaussianBlur(prev, (k, k), 0)
        curr = cv2.GaussianBlur(curr, (k, k), 0)
    diff = cv2.absdiff(prev, curr)
    thresh_val = float(params.get("threshold", 25.0))
    _, mask = cv2.threshold(diff, thresh_val, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, None, iterations=2)
    min_area = float(params.get("min_area", 200.0))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(c)
            regions.append({"x": int(x), "y": int(y), "width": int(w), "height": int(h), "area": area})
    regions.sort(key=lambda r: r["area"], reverse=True)
    nonzero = int(cv2.countNonZero(mask))
    ratio = float(nonzero / max(1, mask.size))
    result: dict[str, Any] = {
        "detected": len(regions) > 0,
        "region_count": len(regions),
        "motion_ratio": ratio,
        "regions": regions,
    }
    if bool(params.get("return_mask", True)):
        result["mask"] = image_meta(state.images.put(mask), mask)
    return result


def template_match(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params, "image_id")
    tpl = require_image(state, params, "template_id")
    method_name = str(params.get("method", "ccoeff_normed")).lower()
    methods = {
        "ccoeff_normed": cv2.TM_CCOEFF_NORMED,
        "ccorr_normed": cv2.TM_CCORR_NORMED,
        "sqdiff_normed": cv2.TM_SQDIFF_NORMED,
    }
    if method_name not in methods:
        raise VisionError("arg", f"unknown template match method '{method_name}'")
    res = cv2.matchTemplate(img, tpl, methods[method_name])
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    if method_name == "sqdiff_normed":
        score = float(1.0 - min_val)
        x, y = int(min_loc[0]), int(min_loc[1])
    else:
        score = float(max_val)
        x, y = int(max_loc[0]), int(max_loc[1])
    th, tw = tpl.shape[:2]
    return {"x": x, "y": y, "width": int(tw), "height": int(th), "score": score}


def tracker_create(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    img = require_image(state, params)
    algo = str(params.get("algorithm", "csrt")).lower()
    bbox = params.get("bbox")
    if not bbox or len(bbox) != 4:
        raise VisionError("arg", "bbox must be [x, y, width, height]")
    factories = {
        "csrt": getattr(cv2, "TrackerCSRT_create", None),
        "kcf": getattr(cv2, "TrackerKCF_create", None),
        "mil": getattr(cv2, "TrackerMIL_create", None),
    }
    factory = factories.get(algo)
    if factory is None:
        raise VisionError("unsupported", f"tracker '{algo}' is not available in this OpenCV build")
    tracker = factory()
    box = tuple(int(v) for v in bbox)
    tracker.init(img, box)
    hid = state.trackers.put({"tracker": tracker, "algorithm": algo})
    return {"id": hid, "algorithm": algo, "bbox": list(box)}


def tracker_update(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    entry = state.trackers.get(int(params["tracker_id"]))
    img = require_image(state, params)
    ok, box = entry["tracker"].update(img)
    return {
        "ok": bool(ok),
        "algorithm": entry["algorithm"],
        "x": float(box[0]),
        "y": float(box[1]),
        "width": float(box[2]),
        "height": float(box[3]),
    }


def tracker_release(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    return {"released": state.trackers.remove(int(params.get("tracker_id", -1))) is not None}


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, a[2]) * max(0.0, a[3]) + max(0.0, b[2]) * max(0.0, b[3]) - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class _IoUTrack:
    track_id: int
    box: list[float]
    label: str = ""
    score: float = 1.0
    age: int = 0
    hits: int = 1


@dataclass
class _IoUTracker:
    iou_threshold: float = 0.3
    max_age: int = 10
    next_id: int = 1
    tracks: list[_IoUTrack] = field(default_factory=list)

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            for di, det in enumerate(detections):
                box = [float(det["x"]), float(det["y"]), float(det["width"]), float(det["height"])]
                val = _iou(tr.box, box)
                if val >= self.iou_threshold:
                    pairs.append((val, ti, di))
        pairs.sort(key=lambda p: p[0], reverse=True)
        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            det = detections[di]
            tr = self.tracks[ti]
            tr.box = [float(det["x"]), float(det["y"]), float(det["width"]), float(det["height"])]
            tr.label = str(det.get("label", tr.label))
            tr.score = float(det.get("score", tr.score))
            tr.age = 0
            tr.hits += 1
        for ti, tr in enumerate(self.tracks):
            if ti not in matched_tracks:
                tr.age += 1
        self.tracks = [tr for tr in self.tracks if tr.age <= self.max_age]
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            self.tracks.append(_IoUTrack(
                track_id=self.next_id,
                box=[float(det["x"]), float(det["y"]), float(det["width"]), float(det["height"])],
                label=str(det.get("label", "")),
                score=float(det.get("score", 1.0)),
            ))
            self.next_id += 1
        return [
            {
                "track_id": tr.track_id,
                "x": tr.box[0], "y": tr.box[1], "width": tr.box[2], "height": tr.box[3],
                "label": tr.label, "score": tr.score, "hits": tr.hits, "age": tr.age,
            }
            for tr in self.tracks
            if tr.age == 0
        ]


def iou_tracker_create(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    tracker = _IoUTracker(
        iou_threshold=float(params.get("iou_threshold", 0.3)),
        max_age=int(params.get("max_age", 10)),
    )
    return {"id": state.iou_trackers.put(tracker)}


def iou_tracker_update(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    tracker = state.iou_trackers.get(int(params["tracker_id"]))
    active = tracker.update(list(params.get("detections", [])))
    return {"count": len(active), "tracks": active}


def iou_tracker_release(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    return {"released": state.iou_trackers.remove(int(params.get("tracker_id", -1))) is not None}


OPS = {
    "feature.detect": feature_detect,
    "feature.match": feature_match,
    "feature.homography": feature_homography,
    "feature.optical_flow_sparse": optical_flow_sparse,
    "feature.optical_flow_dense": optical_flow_dense,
    "feature.bg_subtractor_create": bg_subtractor_create,
    "feature.bg_subtractor_apply": bg_subtractor_apply,
    "feature.bg_subtractor_release": bg_subtractor_release,
    "feature.motion_detect": motion_detect,
    "feature.template_match": template_match,
    "feature.tracker_create": tracker_create,
    "feature.tracker_update": tracker_update,
    "feature.tracker_release": tracker_release,
    "feature.iou_tracker_create": iou_tracker_create,
    "feature.iou_tracker_update": iou_tracker_update,
    "feature.iou_tracker_release": iou_tracker_release,
}
