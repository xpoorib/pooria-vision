# Segment: thresholding, color masking, connected components, contours, k-means, GrabCut, Watershed.

use Vision.
use Image.

function threshold(img as ImageHandle, thresh as Num, max_val as Num, mode as Text) as ImageHandle
  return Image.wrap(Vision.call_op("segment.threshold", {
    "image_id": img.id, "thresh": thresh, "max_val": max_val, "mode": mode
  })).
end

function otsu(img as ImageHandle, invert as Bool) as Map[Any, Any]
  return Vision.call_op("segment.otsu", {"image_id": img.id, "invert": invert}).
end

function adaptive_threshold(img as ImageHandle, method as Text, block_size as Int, c_val as Num, invert as Bool) as ImageHandle
  return Image.wrap(Vision.call_op("segment.adaptive", {
    "image_id": img.id, "method": method, "block_size": block_size, "c": c_val, "invert": invert
  })).
end

function in_range(img as ImageHandle, lower as List[Any], upper as List[Any]) as ImageHandle
  return Image.wrap(Vision.call_op("segment.in_range", {
    "image_id": img.id, "lower": lower, "upper": upper
  })).
end

function connected_components(mask as ImageHandle, min_area as Int) as Map[Any, Any]
  return Vision.call_op("segment.connected_components", {"image_id": mask.id, "min_area": min_area}).
end

function contours(mask as ImageHandle, min_area as Num, approx_epsilon as Num) as Map[Any, Any]
  return Vision.call_op("segment.contours", {
    "image_id": mask.id, "min_area": min_area, "approx_epsilon": approx_epsilon, "external_only": true
  }).
end

function kmeans(img as ImageHandle, k as Int, attempts as Int) as Map[Any, Any]
  return Vision.call_op("segment.kmeans", {"image_id": img.id, "k": k, "attempts": attempts}).
end

function grabcut(img as ImageHandle, x as Int, y as Int, width as Int, height as Int, iterations as Int) as Map[Any, Any]
  return Vision.call_op("segment.grabcut", {
    "image_id": img.id, "x": x, "y": y, "width": width, "height": height, "iterations": iterations
  }).
end

function watershed(img as ImageHandle, dist_ratio as Num) as Map[Any, Any]
  return Vision.call_op("segment.watershed", {"image_id": img.id, "dist_ratio": dist_ratio}).
end

function mask_apply(img as ImageHandle, mask as ImageHandle) as ImageHandle
  return Image.wrap(Vision.call_op("segment.mask_apply", {"image_id": img.id, "mask_id": mask.id})).
end
