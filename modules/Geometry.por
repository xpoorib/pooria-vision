# Geometry: perspective/affine warps, document scanning, and ArUco/AprilTag markers.

use Vision.
use Image.

function get_perspective_transform(src as List[Any], dst as List[Any]) as Map[Any, Any]
  return Vision.call_op("geometry.get_perspective_transform", {"src": src, "dst": dst}).
end

function warp_perspective(img as ImageHandle, matrix as List[Any], width as Int, height as Int) as ImageHandle
  return Image.wrap(Vision.call_op("geometry.warp_perspective", {
    "image_id": img.id, "matrix": matrix, "width": width, "height": height
  })).
end

function warp_affine(img as ImageHandle, matrix as List[Any], width as Int, height as Int) as ImageHandle
  return Image.wrap(Vision.call_op("geometry.warp_affine", {
    "image_id": img.id, "matrix": matrix, "width": width, "height": height
  })).
end

function four_point_transform(img as ImageHandle, points as List[Any]) as ImageHandle
  return Image.wrap(Vision.call_op("geometry.four_point_transform", {
    "image_id": img.id, "points": points
  })).
end

function detect_document_quad(img as ImageHandle, canny_low as Num, canny_high as Num, min_area_ratio as Num) as Map[Any, Any]
  return Vision.call_op("geometry.detect_document_quad", {
    "image_id": img.id, "canny_low": canny_low, "canny_high": canny_high, "min_area_ratio": min_area_ratio
  }).
end

# dictionary: "4x4_50", "4x4_100", "5x5_100", "6x6_250", "apriltag_16h5", "apriltag_36h11", ...
function generate_marker(dictionary as Text, marker_id as Int, size as Int, border as Int) as ImageHandle
  return Image.wrap(Vision.call_op("geometry.generate_marker", {
    "dictionary": dictionary, "marker_id": marker_id, "size": size, "border": border
  })).
end

function detect_markers(img as ImageHandle, dictionary as Text) as Map[Any, Any]
  return Vision.call_op("geometry.detect_markers", {
    "image_id": img.id, "dictionary": dictionary
  }).
end

function estimate_marker_pose(corners as List[Any], marker_length as Num, calibration_id as Int) as Map[Any, Any]
  return Vision.call_op("geometry.estimate_marker_pose", {
    "corners": corners, "marker_length": marker_length, "calibration_id": calibration_id
  }).
end
