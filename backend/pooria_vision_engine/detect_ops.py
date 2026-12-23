"""Face detection (no identity by default), object detection, landmarks, and offline ONNX inference."""
from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

from .protocol import EngineState, VisionError, _preferred_ort_providers, require_image


def _load_haar_cascade(variant: str = "frontal") -> cv2.CascadeClassifier:
    names = {
        "frontal": "haarcascade_frontalface_default.xml",
        "frontal_alt2": "haarcascade_frontalface_alt2.xml",
        "profile": "haarcascade_profileface.xml",
    }
    filename = names.get(variant, names["frontal"])
    base = getattr(getattr(cv2, "data", None), "haarcascades", "")
    path = os.path.join(base, filename)
    if not os.path.isfile(path):
        raise VisionError("unsupported", f"Haar cascade not found: {path}")
    clf = cv2.CascadeClassifier(path)
    if clf.empty():
        raise VisionError("io", f"failed to load Haar cascade: {path}")
    return clf


def detect_faces(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    """Privacy-first face detection: bounding boxes (+ optional 5 YuNet landmarks) ONLY.

    Identity recognition, face embeddings, and name tagging are disabled by default.
    """
    if bool(params.get("identify", False)) and not state.allow_identity:
        raise VisionError(
            "privacy",
            "face identity recognition is disabled by default in POORIA Vision; only anonymous face detection is permitted",
        )
    img = require_image(state, params)
    method = str(params.get("method", "auto")).lower()
    model_path = params.get("model_path")
    score_threshold = float(params.get("score_threshold", 0.6))
    nms_threshold = float(params.get("nms_threshold", 0.3))

    if model_path and (method in ("auto", "yunet")):
        mp = state.require_local_path(str(model_path), "YuNet face model")
        if not os.path.isfile(mp):
            raise VisionError("io", f"face detector model not found: {mp}")
        if not hasattr(cv2, "FaceDetectorYN"):
            raise VisionError("unsupported", "OpenCV FaceDetectorYN is unavailable in this build")
        h, w = img.shape[:2]
        bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        detector = cv2.FaceDetectorYN.create(mp, "", (w, h), score_threshold, nms_threshold, 5000)
        _, raw_faces = detector.detect(bgr)
        faces = []
        if raw_faces is not None:
            for row in raw_faces:
                x, y, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                landmarks = [
                    {"name": "right_eye", "x": float(row[4]), "y": float(row[5])},
                    {"name": "left_eye", "x": float(row[6]), "y": float(row[7])},
                    {"name": "nose_tip", "x": float(row[8]), "y": float(row[9])},
                    {"name": "right_mouth", "x": float(row[10]), "y": float(row[11])},
                    {"name": "left_mouth", "x": float(row[12]), "y": float(row[13])},
                ]
                faces.append({
                    "x": x, "y": y, "width": bw, "height": bh,
                    "score": float(row[14]),
                    "landmarks": landmarks,
                })
        return {
            "method": "yunet_onnx",
            "identity_recognition": False,
            "count": len(faces),
            "faces": faces,
        }

    # Default built-in Haar cascade (Apache 2.0 / BSD bundled with OpenCV, offline)
    variant = str(params.get("variant", "frontal")).lower()
    clf = _load_haar_cascade(variant)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    scale_factor = float(params.get("scale_factor", 1.1))
    min_neighbors = int(params.get("min_neighbors", 5))
    min_size = int(params.get("min_size", 30))
    rects = clf.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(min_size, min_size),
    )
    faces = [
        {"x": int(x), "y": int(y), "width": int(w), "height": int(h), "score": None, "landmarks": []}
        for (x, y, w, h) in rects
    ]
    return {
        "method": f"haar_{variant}",
        "identity_recognition": False,
        "count": len(faces),
        "faces": faces,
    }


def _nms(boxes: np.ndarray, scores: np.ndarray, score_thresh: float, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    xywh = [[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in boxes]
    indices = cv2.dnn.NMSBoxes(xywh, [float(s) for s in scores], score_thresh, iou_thresh)
    if len(indices) == 0:
        return []
    return [int(i) for i in np.array(indices).flatten()]


def inference_load(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    path = state.require_local_path(str(params.get("model_path", "")), "model")
    if not os.path.isfile(path):
        raise VisionError("io", f"model file not found: {path}")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise VisionError("unsupported", "onnxruntime is not installed") from exc
    requested_device = str(params.get("device", state.preferred_device))
    providers = _preferred_ort_providers(requested_device)
    sess_opts = ort.SessionOptions()
    if "num_threads" in params:
        sess_opts.intra_op_num_threads = max(1, int(params["num_threads"]))
    try:
        session = ort.InferenceSession(path, sess_options=sess_opts, providers=providers)
    except Exception as exc:
        raise VisionError("model", f"failed to load ONNX model '{path}': {exc}") from exc
    inputs = [{"name": i.name, "shape": [d if isinstance(d, int) else -1 for d in i.shape], "type": i.type} for i in session.get_inputs()]
    outputs = [{"name": o.name, "shape": [d if isinstance(d, int) else -1 for d in o.shape], "type": o.type} for o in session.get_outputs()]
    hid = state.models.put({
        "session": session,
        "path": path,
        "inputs": inputs,
        "outputs": outputs,
        "providers": list(session.get_providers()),
    })
    return {
        "id": hid,
        "path": path,
        "runtime": "onnxruntime",
        "providers": list(session.get_providers()),
        "inputs": inputs,
        "outputs": outputs,
    }


def inference_info(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    entry = state.models.get(int(params["model_id"]))
    return {
        "id": int(params["model_id"]),
        "path": entry["path"],
        "runtime": "onnxruntime",
        "providers": entry["providers"],
        "inputs": entry["inputs"],
        "outputs": entry["outputs"],
    }


def inference_run(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    entry = state.models.get(int(params["model_id"]))
    session = entry["session"]
    feed: dict[str, np.ndarray] = {}
    if "image_id" in params:
        img = require_image(state, params)
        in_meta = entry["inputs"][0]
        input_name = str(params.get("input_name", in_meta["name"]))
        in_shape = in_meta["shape"]
        target_h = int(params.get("height", in_shape[2] if len(in_shape) == 4 and in_shape[2] > 0 else img.shape[0]))
        target_w = int(params.get("width", in_shape[3] if len(in_shape) == 4 and in_shape[3] > 0 else img.shape[1]))
        swap_rb = bool(params.get("swap_rb", True))
        scale = float(params.get("scale", 1.0 / 255.0))
        blob = cv2.dnn.blobFromImage(img, scalefactor=scale, size=(target_w, target_h), swapRB=swap_rb, crop=False)
        feed[input_name] = blob.astype(np.float32)
    elif "inputs" in params and isinstance(params["inputs"], dict):
        for name, data in params["inputs"].items():
            feed[str(name)] = np.array(data, dtype=np.float32)
    else:
        raise VisionError("arg", "inference.run requires either 'image_id' or 'inputs' dict")
    try:
        raw_outputs = session.run(None, feed)
    except Exception as exc:
        raise VisionError("inference", f"ONNX inference failed: {exc}") from exc
    out_meta = entry["outputs"]
    outputs = []
    for i, arr in enumerate(raw_outputs):
        flat = np.array(arr, dtype=np.float32)
        outputs.append({
            "name": out_meta[i]["name"] if i < len(out_meta) else f"out_{i}",
            "shape": [int(d) for d in flat.shape],
            "data": flat.tolist() if flat.size <= 65536 else [],
            "truncated": bool(flat.size > 65536),
            "min": float(np.min(flat)) if flat.size else 0.0,
            "max": float(np.max(flat)) if flat.size else 0.0,
        })
    return {"providers": entry["providers"], "outputs": outputs}


def inference_release(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    return {"released": state.models.remove(int(params.get("model_id", -1))) is not None}


def detect_objects(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    """Real object detection: either OpenCV HOG person detector or an ONNX detection model."""
    img = require_image(state, params)
    method = str(params.get("method", "onnx")).lower()
    conf_thresh = float(params.get("confidence", 0.35))
    iou_thresh = float(params.get("iou", 0.45))
    labels = list(params.get("labels", []))

    if method == "hog_person":
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        win_stride = tuple(params.get("win_stride", [8, 8]))
        rects, weights = hog.detectMultiScale(img, winStride=win_stride, padding=(8, 8), scale=1.05)
        dets = []
        for (x, y, w, h), weight in zip(rects, weights):
            score = float(weight)
            if score >= conf_thresh:
                dets.append({
                    "x": int(x), "y": int(y), "width": int(w), "height": int(h),
                    "class_id": 0, "label": "person", "score": score,
                })
        return {"method": "opencv_hog_person", "count": len(dets), "detections": dets}

    if "model_id" in params:
        entry = state.models.get(int(params["model_id"]))
        session = entry["session"]
        owned = False
    else:
        mp = state.require_local_path(str(params.get("model_path", "")), "object detection model")
        if not os.path.isfile(mp):
            raise VisionError(
                "io",
                f"object detection model not found: {mp} (no fake detections are generated; pass a valid ONNX model or use method='hog_person')",
            )
        loaded = inference_load(state, {"model_path": mp, "device": params.get("device", state.preferred_device)})
        entry = state.models.get(loaded["id"])
        session = entry["session"]
        owned = True

    try:
        in_meta = entry["inputs"][0]
        ih, iw = img.shape[:2]
        th = int(params.get("input_height", in_meta["shape"][2] if len(in_meta["shape"]) == 4 and in_meta["shape"][2] > 0 else 640))
        tw = int(params.get("input_width", in_meta["shape"][3] if len(in_meta["shape"]) == 4 and in_meta["shape"][3] > 0 else 640))
        blob = cv2.dnn.blobFromImage(img, scalefactor=1.0 / 255.0, size=(tw, th), swapRB=True, crop=False).astype(np.float32)
        raw = session.run(None, {in_meta["name"]: blob})
    finally:
        if owned:
            state.models.remove(loaded["id"])

    out = np.squeeze(raw[0])
    boxes: list[list[float]] = []
    scores: list[float] = []
    class_ids: list[int] = []
    x_scale = iw / float(tw)
    y_scale = ih / float(th)

    if out.ndim == 2:
        # Support YOLOv8/v11 transposed (4+C, N) or standard (N, 6) [x1,y1,x2,y2,score,cls]
        if out.shape[1] == 6 and out.shape[0] != 6:
            for row in out:
                score = float(row[4])
                if score < conf_thresh:
                    continue
                x1, y1, x2, y2 = float(row[0]) * x_scale, float(row[1]) * y_scale, float(row[2]) * x_scale, float(row[3]) * y_scale
                boxes.append([x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)])
                scores.append(score)
                class_ids.append(int(row[5]))
        else:
            preds = out.T if out.shape[0] < out.shape[1] else out
            if preds.shape[1] >= 5:
                for row in preds:
                    cls_scores = row[4:]
                    cid = int(np.argmax(cls_scores))
                    score = float(cls_scores[cid])
                    if score < conf_thresh:
                        continue
                    cx, cy, bw, bh = float(row[0]) * x_scale, float(row[1]) * y_scale, float(row[2]) * x_scale, float(row[3]) * y_scale
                    boxes.append([cx - bw / 2.0, cy - bh / 2.0, bw, bh])
                    scores.append(score)
                    class_ids.append(cid)

    keep = _nms(np.array(boxes) if boxes else np.empty((0, 4)), np.array(scores), conf_thresh, iou_thresh)
    dets = []
    for idx in keep:
        cid = class_ids[idx]
        label = labels[cid] if cid < len(labels) else f"class_{cid}"
        b = boxes[idx]
        dets.append({
            "x": b[0], "y": b[1], "width": b[2], "height": b[3],
            "class_id": cid, "label": label, "score": scores[idx],
        })
    return {
        "method": "onnxruntime",
        "providers": entry["providers"],
        "output_shape": [int(d) for d in out.shape],
        "count": len(dets),
        "detections": dets,
    }


def detect_hands(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    """Hand tracking: MediaPipe HandLandmarker when available & model provided,
    or explicit classical convexity-defect gesture heuristic when method='contour_heuristic'.
    """
    img = require_image(state, params)
    method = str(params.get("method", "auto")).lower()
    model_path = params.get("model_path")

    if method in ("mediapipe", "auto") and model_path:
        mp_path = state.require_local_path(str(model_path), "hand landmarker model")
        if not os.path.isfile(mp_path):
            raise VisionError("io", f"hand landmarker model not found: {mp_path}")
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as exc:
            raise VisionError("unsupported", "mediapipe is not installed; install with pip install mediapipe") from exc
        rgb = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        base_opts = mp_python.BaseOptions(model_asset_path=mp_path)
        opts = mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            num_hands=int(params.get("max_hands", 2)),
        )
        with mp_vision.HandLandmarker.create_from_options(opts) as landmarker:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect(mp_img)
        hands = []
        for hi, lms in enumerate(res.hand_landmarks or []):
            handedness = ""
            if res.handedness and hi < len(res.handedness) and res.handedness[hi]:
                handedness = res.handedness[hi][0].category_name
            hands.append({
                "handedness": handedness,
                "landmarks": [{"x": float(p.x), "y": float(p.y), "z": float(p.z)} for p in lms],
            })
        return {"method": "mediapipe_hand_landmarker", "count": len(hands), "hands": hands}

    if method == "mediapipe":
        raise VisionError("arg", "mediapipe hand landmark tracking requires a valid 'model_path' (.task bundle)")

    # Explicit classical contour + convexity defects heuristic (NOT an ML landmark model!)
    if bool(params.get("is_mask", False)):
        mask = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        ycrcb = cv2.cvtColor(img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2YCrCb)
        lower = np.array(params.get("lower_ycrcb", [0, 133, 77]), dtype=np.uint8)
        upper = np.array(params.get("upper_ycrcb", [255, 173, 127]), dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower, upper)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(params.get("min_area", 1000.0))
    hands = []
    for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[: int(params.get("max_hands", 2))]:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        hull_pts = cv2.convexHull(cnt, returnPoints=True)
        hull_area = float(cv2.contourArea(hull_pts))
        solidity = area / max(1.0, hull_area)
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        finger_gaps = 0
        if hull_idx is not None and len(hull_idx) > 3 and len(cnt) > 3:
            defects = cv2.convexityDefects(cnt, hull_idx)
            if defects is not None:
                defects_arr = np.array(defects).reshape(-1, 4)
                for row in defects_arr:
                    s, e, f, d = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                    start = np.array(cnt[s][0], dtype=np.float64)
                    end = np.array(cnt[e][0], dtype=np.float64)
                    far = np.array(cnt[f][0], dtype=np.float64)
                    a = np.linalg.norm(end - start)
                    b = np.linalg.norm(far - start)
                    c = np.linalg.norm(end - far)
                    if b * c > 1e-6:
                        cos_angle = np.clip((b * b + c * c - a * a) / (2.0 * b * c), -1.0, 1.0)
                        angle_deg = float(np.degrees(np.arccos(cos_angle)))
                        if angle_deg <= 90.0 and d > 15 * 256:
                            finger_gaps += 1
        est_fingers = min(5, finger_gaps + 1) if finger_gaps > 0 else (1 if solidity < 0.78 else 0)
        gesture = "open_palm" if est_fingers >= 4 else ("fist" if est_fingers == 0 and solidity > 0.8 else f"{est_fingers}_fingers")
        hands.append({
            "x": int(x), "y": int(y), "width": int(w), "height": int(h),
            "area": area, "solidity": float(solidity),
            "convexity_defects": int(finger_gaps),
            "estimated_fingers": int(est_fingers),
            "gesture": gesture,
            "landmarks": [],
        })
    return {
        "method": "contour_convexity_heuristic",
        "ml_landmarks": False,
        "count": len(hands),
        "hands": hands,
    }


def detect_pose(state: EngineState, params: dict[str, Any]) -> dict[str, Any]:
    """Body pose landmarks via MediaPipe PoseLandmarker (requires installed mediapipe + .task model)."""
    img = require_image(state, params)
    model_path = params.get("model_path")
    if not model_path:
        return {
            "available": False,
            "method": "mediapipe_pose_landmarker",
            "reason": "pose landmark tracking requires a local MediaPipe PoseLandmarker .task model file (no fake poses generated)",
            "poses": [],
        }
    mp_path = state.require_local_path(str(model_path), "pose landmarker model")
    if not os.path.isfile(mp_path):
        raise VisionError("io", f"pose landmarker model not found: {mp_path}")
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except ImportError as exc:
        raise VisionError("unsupported", "mediapipe is not installed; install with pip install mediapipe") from exc
    rgb = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    base_opts = mp_python.BaseOptions(model_asset_path=mp_path)
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=base_opts,
        num_poses=int(params.get("max_poses", 1)),
    )
    with mp_vision.PoseLandmarker.create_from_options(opts) as landmarker:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect(mp_img)
    poses = [
        {"landmarks": [{"x": float(p.x), "y": float(p.y), "z": float(p.z)} for p in lms]}
        for lms in (res.pose_landmarks or [])
    ]
    return {"available": True, "method": "mediapipe_pose_landmarker", "count": len(poses), "poses": poses}


def detect_capabilities(_state: EngineState, _params: dict[str, Any]) -> dict[str, Any]:
    has_mediapipe = False
    try:
        import mediapipe  # noqa: F401
        has_mediapipe = True
    except ImportError:
        pass
    has_ort = False
    ort_version = None
    try:
        import onnxruntime as ort
        has_ort = True
        ort_version = ort.__version__
    except ImportError:
        pass
    return {
        "face_haar": True,
        "face_yunet": hasattr(cv2, "FaceDetectorYN"),
        "face_identity_default": False,
        "object_hog_person": hasattr(cv2, "HOGDescriptor"),
        "object_onnx": has_ort,
        "onnxruntime_version": ort_version,
        "mediapipe_installed": has_mediapipe,
        "hand_contour_heuristic": True,
    }


OPS = {
    "detect.faces": detect_faces,
    "detect.objects": detect_objects,
    "detect.hands": detect_hands,
    "detect.pose": detect_pose,
    "detect.capabilities": detect_capabilities,
    "inference.load": inference_load,
    "inference.info": inference_info,
    "inference.run": inference_run,
    "inference.release": inference_release,
}
