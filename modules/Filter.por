# Filter: smoothing, sharpening, custom convolution, morphology, and edge detection.

use Vision.
use Image.

function blur(img as ImageHandle, ksize as Int) as ImageHandle
  return Image.wrap(Vision.call_op("filter.blur", {"image_id": img.id, "ksize": ksize})).
end

function gaussian_blur(img as ImageHandle, ksize as Int, sigma as Num) as ImageHandle
  return Image.wrap(Vision.call_op("filter.gaussian_blur", {"image_id": img.id, "ksize": ksize, "sigma": sigma})).
end

function median_blur(img as ImageHandle, ksize as Int) as ImageHandle
  return Image.wrap(Vision.call_op("filter.median_blur", {"image_id": img.id, "ksize": ksize})).
end

function bilateral(img as ImageHandle, d as Int, sigma_color as Num, sigma_space as Num) as ImageHandle
  return Image.wrap(Vision.call_op("filter.bilateral", {
    "image_id": img.id, "d": d, "sigma_color": sigma_color, "sigma_space": sigma_space
  })).
end

function convolve(img as ImageHandle, kernel as List[Any], normalize as Bool) as ImageHandle
  return Image.wrap(Vision.call_op("filter.convolve", {
    "image_id": img.id, "kernel": kernel, "normalize": normalize
  })).
end

function sharpen(img as ImageHandle, strength as Num) as ImageHandle
  return Image.wrap(Vision.call_op("filter.sharpen", {"image_id": img.id, "strength": strength})).
end

function emboss(img as ImageHandle) as ImageHandle
  return Image.wrap(Vision.call_op("filter.emboss", {"image_id": img.id})).
end

# op: "erode", "dilate", "open", "close", "gradient", "tophat", "blackhat".
function morph(img as ImageHandle, op as Text, ksize as Int, iterations as Int) as ImageHandle
  return Image.wrap(Vision.call_op("filter.morph", {
    "image_id": img.id, "op": op, "ksize": ksize, "iterations": iterations, "shape": "rect"
  })).
end

function sobel(img as ImageHandle, dx as Int, dy as Int, ksize as Int) as ImageHandle
  return Image.wrap(Vision.call_op("filter.sobel", {
    "image_id": img.id, "dx": dx, "dy": dy, "ksize": ksize, "magnitude": true
  })).
end

function scharr(img as ImageHandle, dx as Int, dy as Int) as ImageHandle
  return Image.wrap(Vision.call_op("filter.scharr", {"image_id": img.id, "dx": dx, "dy": dy})).
end

function laplacian(img as ImageHandle, ksize as Int) as ImageHandle
  return Image.wrap(Vision.call_op("filter.laplacian", {"image_id": img.id, "ksize": ksize})).
end

function canny(img as ImageHandle, low as Num, high as Num) as ImageHandle
  return Image.wrap(Vision.call_op("filter.canny", {"image_id": img.id, "low": low, "high": high})).
end

function auto_canny(img as ImageHandle, sigma as Num) as Map[Any, Any]
  return Vision.call_op("filter.auto_canny", {"image_id": img.id, "sigma": sigma}).
end
