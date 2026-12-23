# POORIA Vision example: Offline ONNX Object Detection, Tracking & Ecosystem Integration
use Vision.
use Image.
use Feature.
use Detect.
use Integrate.
use Conversion.

print("Local-only privacy mode: " + to_text(Vision.local_only())).
let dev as Map[Any, Any] be Vision.set_device("cpu").
print("Active ORT providers: " + to_text(dev["active_ort_providers"])).

let scene as ImageHandle be Image.load("tests/fixtures/scene.png").

# 1. Privacy-first face detection (NO identity recognition by default)
let face_res as Map[Any, Any] be Detect.faces(scene, {}).
print("Face method=" + Conversion.expect_text(face_res["method"]) + " identity_recognition=" + to_text(face_res["identity_recognition"]) + " count=" + to_text(face_res["count"])).

# 2. Offline ONNX Runtime inference on deterministic test graph (tiny_det.onnx)
let det_res as Map[Any, Any] be Detect.objects(scene, {
  "method": "onnx",
  "model_path": "tests/fixtures/tiny_det.onnx",
  "confidence": 0.3,
  "iou": 0.45,
  "labels": ["box", "circle"]
}).
print("ONNX detections: " + to_text(det_res["count"]) + " via " + to_text(det_res["providers"])).

# 3. Multi-object IoU tracking across two frames
let trk_id as Int be Feature.iou_tracker_create(0.3, 5).
let dets as List[Any] be Conversion.expect_list(det_res["detections"]).
let t1 as Map[Any, Any] be Feature.iou_tracker_update(trk_id, dets).
print("Active tracks frame 1: " + to_text(t1["count"])).
Feature.iou_tracker_release(trk_id).

# 4. Ecosystem integration adapters (local metadata only, nothing transmitted)
let ai_msg as Map[Any, Any] be Integrate.ai_message("Summarize detected objects:", det_res).
let mob_fx as Map[Any, Any] be Integrate.mobile_camera_effect("capture_btn").
print("AI role=" + Conversion.expect_text(ai_msg["role"]) + " Mobile effect=" + Conversion.expect_text(mob_fx["type"])).

Image.release_all().
