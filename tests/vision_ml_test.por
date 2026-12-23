# POORIA end-to-end tests: Privacy guards, faces (no identity), ONNX detection, hands/pose, Integrate
use Vision.
use Image.
use Detect.
use Feature.
use Integrate.
use Conversion.

# Privacy guard blocks network URLs by default
let blocked_net as Bool be false.
attempt
  Image.load("https://example.com/camera.jpg").
rescue e as Error
  assert(e.kind == "privacy", "expected privacy fault for URL, got " + e.kind).
  set blocked_net to true.
end
assert(blocked_net, "network URL must be blocked when local_only is true").

let scene as ImageHandle be Image.load("tests/fixtures/scene.png").

# Face detection without identity recognition
let faces as Map[Any, Any] be Detect.faces(scene, {}).
assert(not Conversion.expect_bool(faces["identity_recognition"]), "identity recognition must be false by default").

let blocked_id as Bool be false.
attempt
  Detect.faces(scene, {"identify": true}).
rescue e as Error
  assert(e.kind == "privacy", "expected privacy fault for identify=true, got " + e.kind).
  set blocked_id to true.
end
assert(blocked_id, "face identity request must be blocked by default").

# Real ONNX Runtime object detection (tiny_det.onnx) + IoU tracking
let dets as Map[Any, Any] be Detect.objects(scene, {
  "method": "onnx",
  "model_path": "tests/fixtures/tiny_det.onnx",
  "confidence": 0.3,
  "labels": ["box", "circle"]
}).
assert(Conversion.expect_text(dets["method"]) == "onnxruntime", "expected onnxruntime method").
assert(Conversion.expect_int(dets["count"]) >= 1, "expected >= 1 detection from tiny_det.onnx").

let missing_err as Bool be false.
attempt
  Detect.objects(scene, {"method": "onnx", "model_path": "tests/fixtures/does_not_exist.onnx"}).
rescue e as Error
  set missing_err to true.
end
assert(missing_err, "missing ONNX model must fail honestly without fake detections").

# Hand heuristic (transparently labeled as non-ML)
let mask as ImageHandle be Image.load_mode("tests/fixtures/hand_mask.png", "gray").
let hands as Map[Any, Any] be Detect.hands(mask, {"method": "contour_heuristic", "is_mask": true, "min_area": 500.0}).
assert(not Conversion.expect_bool(hands["ml_landmarks"]), "contour heuristic must declare ml_landmarks=false").
assert(Conversion.expect_int(hands["count"]) >= 1, "expected >= 1 hand contour").

# Pose honestly reports unavailable without model
let pose as Map[Any, Any] be Detect.pose(scene, {}).
assert(not Conversion.expect_bool(pose["available"]), "pose without model must report available=false").

# Ecosystem adapters
let msg as Map[Any, Any] be Integrate.ai_message("Detected:", dets).
assert(Conversion.expect_text(msg["role"]) == "user", "ai_message role mismatch").
let fx as Map[Any, Any] be Integrate.mobile_camera_effect("cam1").
assert(Conversion.expect_text(fx["type"]) == "camera.capture", "mobile effect mismatch").
let xr as Map[Any, Any] be Integrate.xr_pose_packet(7, {"ok": true, "rvec": [0.0, 0.0, 0.0], "tvec": [0.0, 0.0, 1.0]}, 640, 480).
assert(Conversion.expect_text(xr["schema"]) == "pooria.xr.pose.v1", "xr schema mismatch").

Image.release_all().
print("vision_ml_test ok").
