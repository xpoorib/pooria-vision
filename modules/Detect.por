# Detect: privacy-first face detection (no identity by default), object detection,
# hand/body landmark tracking, and offline ONNX Runtime ML inference.

use Vision.
use Image.
use Conversion.
use Collections.

function capabilities() as Map[Any, Any]
  return Vision.call_op("detect.capabilities", {}).
end

# Face detection WITHOUT identity recognition by default.
# Uses OpenCV's built-in Haar cascade, or YuNet ONNX if options include "model_path".
function faces(img as ImageHandle, options as Map[Any, Any]) as Map[Any, Any]
  let params as Map[Any, Any] be {"image_id": img.id}.
  for k in ["method", "variant", "model_path", "score_threshold", "nms_threshold", "scale_factor", "min_neighbors", "min_size", "identify"] do
    if Collections.has(options, k) then
      set params[k] to options[k].
    end
  end
  return Vision.call_op("detect.faces", params).
end

# Object detection using either "hog_person" (OpenCV built-in) or an ONNX detection model.
# Never generates fake detections when a model file is missing.
function objects(img as ImageHandle, options as Map[Any, Any]) as Map[Any, Any]
  let params as Map[Any, Any] be {"image_id": img.id}.
  for k in ["method", "model_path", "model_id", "confidence", "iou", "labels", "input_width", "input_height", "device"] do
    if Collections.has(options, k) then
      set params[k] to options[k].
    end
  end
  return Vision.call_op("detect.objects", params).
end

# Hand tracking: MediaPipe HandLandmarker when model_path is provided, or explicitly
# labeled classical contour/convexity-defect gesture heuristic otherwise.
function hands(img as ImageHandle, options as Map[Any, Any]) as Map[Any, Any]
  let params as Map[Any, Any] be {"image_id": img.id}.
  for k in ["method", "model_path", "max_hands", "is_mask", "min_area", "lower_ycrcb", "upper_ycrcb"] do
    if Collections.has(options, k) then
      set params[k] to options[k].
    end
  end
  return Vision.call_op("detect.hands", params).
end

# Body pose landmarks via MediaPipe PoseLandmarker (honestly reports unavailable if no model).
function pose(img as ImageHandle, options as Map[Any, Any]) as Map[Any, Any]
  let params as Map[Any, Any] be {"image_id": img.id}.
  for k in ["model_path", "max_poses"] do
    if Collections.has(options, k) then
      set params[k] to options[k].
    end
  end
  return Vision.call_op("detect.pose", params).
end

# Offline ML inference via ONNX Runtime (CPU + optional GPU execution providers).
function inference_load(model_path as Text, device as Text) as Map[Any, Any]
  return Vision.call_op("inference.load", {"model_path": model_path, "device": device}).
end

function inference_info(model_id as Int) as Map[Any, Any]
  return Vision.call_op("inference.info", {"model_id": model_id}).
end

function inference_run_image(model_id as Int, img as ImageHandle, width as Int, height as Int, scale as Num, swap_rb as Bool) as Map[Any, Any]
  return Vision.call_op("inference.run", {
    "model_id": model_id, "image_id": img.id,
    "width": width, "height": height, "scale": scale, "swap_rb": swap_rb
  }).
end

function inference_run_tensors(model_id as Int, inputs as Map[Any, Any]) as Map[Any, Any]
  return Vision.call_op("inference.run", {"model_id": model_id, "inputs": inputs}).
end

function inference_release(model_id as Int) as Bool
  let res as Map[Any, Any] be Vision.call_op("inference.release", {"model_id": model_id}).
  return Conversion.expect_bool(res["released"]).
end
