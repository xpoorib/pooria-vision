# Feature: keypoint detection/matching, homography, optical flow, motion, and tracking.

use Vision.
use Image.
use Conversion.

# algorithm: "orb", "sift", "fast", "shi_tomasi" (plus "akaze"/"brisk" when supported by OpenCV build).
function detect(img as ImageHandle, algorithm as Text, max_features as Int) as Map[Any, Any]
  return Vision.call_op("feature.detect", {
    "image_id": img.id, "algorithm": algorithm, "max_features": max_features
  }).
end

function match(a as ImageHandle, b as ImageHandle, algorithm as Text, ratio as Num) as Map[Any, Any]
  return Vision.call_op("feature.match", {
    "image_a": a.id, "image_b": b.id, "algorithm": algorithm, "ratio": ratio
  }).
end

function homography(matches as List[Any], ransac_threshold as Num) as Map[Any, Any]
  return Vision.call_op("feature.homography", {
    "matches": matches, "ransac_threshold": ransac_threshold
  }).
end

# Pyramidal Lucas-Kanade sparse optical flow.
function optical_flow_sparse(prev as ImageHandle, curr as ImageHandle, max_points as Int) as Map[Any, Any]
  return Vision.call_op("feature.optical_flow_sparse", {
    "prev_image": prev.id, "curr_image": curr.id, "max_points": max_points
  }).
end

# Farneback dense optical flow.
function optical_flow_dense(prev as ImageHandle, curr as ImageHandle, visualize as Bool) as Map[Any, Any]
  return Vision.call_op("feature.optical_flow_dense", {
    "prev_image": prev.id, "curr_image": curr.id, "visualize": visualize
  }).
end

# Background subtractor: "mog2" or "knn".
function bg_subtractor_create(method as Text, history as Int) as Int
  let res as Map[Any, Any] be Vision.call_op("feature.bg_subtractor_create", {"method": method, "history": history}).
  return Conversion.expect_int(res["id"]).
end

function bg_subtractor_apply(sub_id as Int, frame as ImageHandle, min_area as Num) as Map[Any, Any]
  return Vision.call_op("feature.bg_subtractor_apply", {
    "subtractor_id": sub_id, "image_id": frame.id, "min_area": min_area
  }).
end

function bg_subtractor_release(sub_id as Int) as Bool
  let res as Map[Any, Any] be Vision.call_op("feature.bg_subtractor_release", {"subtractor_id": sub_id}).
  return Conversion.expect_bool(res["released"]).
end

# Frame-differencing motion detector.
function motion_detect(prev as ImageHandle, curr as ImageHandle, threshold as Num, min_area as Num) as Map[Any, Any]
  return Vision.call_op("feature.motion_detect", {
    "prev_image": prev.id, "curr_image": curr.id, "threshold": threshold, "min_area": min_area, "return_mask": true
  }).
end

function template_match(img as ImageHandle, tpl as ImageHandle, method as Text) as Map[Any, Any]
  return Vision.call_op("feature.template_match", {
    "image_id": img.id, "template_id": tpl.id, "method": method
  }).
end

# Single-object tracker: "csrt", "kcf", or "mil".
function tracker_create(frame as ImageHandle, algorithm as Text, bbox as List[Any]) as Int
  let res as Map[Any, Any] be Vision.call_op("feature.tracker_create", {
    "image_id": frame.id, "algorithm": algorithm, "bbox": bbox
  }).
  return Conversion.expect_int(res["id"]).
end

function tracker_update(tracker_id as Int, frame as ImageHandle) as Map[Any, Any]
  return Vision.call_op("feature.tracker_update", {"tracker_id": tracker_id, "image_id": frame.id}).
end

function tracker_release(tracker_id as Int) as Bool
  let res as Map[Any, Any] be Vision.call_op("feature.tracker_release", {"tracker_id": tracker_id}).
  return Conversion.expect_bool(res["released"]).
end

# Multi-object IoU tracker across detection frames.
function iou_tracker_create(iou_threshold as Num, max_age as Int) as Int
  let res as Map[Any, Any] be Vision.call_op("feature.iou_tracker_create", {
    "iou_threshold": iou_threshold, "max_age": max_age
  }).
  return Conversion.expect_int(res["id"]).
end

function iou_tracker_update(tracker_id as Int, detections as List[Any]) as Map[Any, Any]
  return Vision.call_op("feature.iou_tracker_update", {
    "tracker_id": tracker_id, "detections": detections
  }).
end

function iou_tracker_release(tracker_id as Int) as Bool
  let res as Map[Any, Any] be Vision.call_op("feature.iou_tracker_release", {"tracker_id": tracker_id}).
  return Conversion.expect_bool(res["released"]).
end
