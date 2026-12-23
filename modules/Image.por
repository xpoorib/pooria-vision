# Image: loading, saving, creation, resizing, cropping, color conversion, drawing, and metrics.

use Vision.
use Conversion.

type ImageHandle { id as Int, width as Int, height as Int, channels as Int, dtype as Text }

function wrap(meta as Map[Any, Any]) as ImageHandle
  return ImageHandle {
    id: Conversion.expect_int(meta["id"]),
    width: Conversion.expect_int(meta["width"]),
    height: Conversion.expect_int(meta["height"]),
    channels: Conversion.expect_int(meta["channels"]),
    dtype: Conversion.expect_text(meta["dtype"])
  }.
end

# Load an image from disk. mode: "color", "gray", or "unchanged".
function load(path as Text) as ImageHandle
  return wrap(Vision.call_op("image.load", {"path": path, "mode": "color"})).
end

function load_mode(path as Text, mode as Text) as ImageHandle
  return wrap(Vision.call_op("image.load", {"path": path, "mode": mode})).
end

# Save an image to disk (PNG, JPG, WebP, BMP, TIFF supported by OpenCV).
function save(img as ImageHandle, path as Text) as Map[Any, Any]
  return Vision.call_op("image.save", {"image_id": img.id, "path": path, "quality": 95}).
end

function save_quality(img as ImageHandle, path as Text, quality as Int) as Map[Any, Any]
  return Vision.call_op("image.save", {"image_id": img.id, "path": path, "quality": quality}).
end

# Create a solid-color image (channels: 1, 3, or 4).
function create(width as Int, height as Int, channels as Int, color as List[Any]) as ImageHandle
  return wrap(Vision.call_op("image.create", {"width": width, "height": height, "channels": channels, "color": color})).
end

function blank(width as Int, height as Int) as ImageHandle
  return create(width, height, 3, [0, 0, 0]).
end

function clone(img as ImageHandle) as ImageHandle
  return wrap(Vision.call_op("image.clone", {"image_id": img.id})).
end

function release(img as ImageHandle) as Bool
  let res as Map[Any, Any] be Vision.call_op("image.release", {"image_id": img.id}).
  return Conversion.expect_bool(res["released"]).
end

function release_all() as Int
  let res as Map[Any, Any] be Vision.call_op("image.release_all", {}).
  return Conversion.expect_int(res["released_count"]).
end

function info(img as ImageHandle) as Map[Any, Any]
  return Vision.call_op("image.info", {"image_id": img.id}).
end

function get_pixel(img as ImageHandle, x as Int, y as Int) as List[Any]
  let res as Map[Any, Any] be Vision.call_op("image.get_pixel", {"image_id": img.id, "x": x, "y": y}).
  return Conversion.expect_list(res["values"]).
end

function set_pixel(img as ImageHandle, x as Int, y as Int, values as List[Any]) as Void
  Vision.call_op("image.set_pixel", {"image_id": img.id, "x": x, "y": y, "values": values}).
end

# Resize using "nearest", "linear", "cubic", "area", or "lanczos".
function resize(img as ImageHandle, width as Int, height as Int) as ImageHandle
  return wrap(Vision.call_op("image.resize", {"image_id": img.id, "width": width, "height": height, "interpolation": "linear"})).
end

function resize_mode(img as ImageHandle, width as Int, height as Int, interpolation as Text) as ImageHandle
  return wrap(Vision.call_op("image.resize", {"image_id": img.id, "width": width, "height": height, "interpolation": interpolation})).
end

function crop(img as ImageHandle, x as Int, y as Int, width as Int, height as Int) as ImageHandle
  return wrap(Vision.call_op("image.crop", {"image_id": img.id, "x": x, "y": y, "width": width, "height": height})).
end

function rotate(img as ImageHandle, angle_deg as Num, expand as Bool) as ImageHandle
  return wrap(Vision.call_op("image.rotate", {"image_id": img.id, "angle": angle_deg, "scale": 1.0, "expand": expand})).
end

# mode: "horizontal", "vertical", or "both".
function flip(img as ImageHandle, mode as Text) as ImageHandle
  return wrap(Vision.call_op("image.flip", {"image_id": img.id, "mode": mode})).
end

function pad(img as ImageHandle, top as Int, bottom as Int, left as Int, right as Int, color as List[Any]) as ImageHandle
  return wrap(Vision.call_op("image.pad", {
    "image_id": img.id, "top": top, "bottom": bottom, "left": left, "right": right,
    "border": "constant", "color": color
  })).
end

# conversion: "bgr2rgb", "rgb2bgr", "bgr2gray", "rgb2gray", "gray2bgr", "bgr2hsv", "hsv2bgr",
#             "bgr2lab", "lab2bgr", "bgr2ycrcb", "ycrcb2bgr", "bgr2hls", "bgr2rgba", ...
function convert_color(img as ImageHandle, conversion as Text) as ImageHandle
  return wrap(Vision.call_op("image.convert_color", {"image_id": img.id, "conversion": conversion})).
end

function to_gray(img as ImageHandle) as ImageHandle
  if img.channels == 1 then
    return clone(img).
  end
  return convert_color(img, "bgr2gray").
end

function split_channels(img as ImageHandle) as List[Any]
  let res as Map[Any, Any] be Vision.call_op("image.split", {"image_id": img.id}).
  return Conversion.expect_list(res["channels"]).
end

function merge_channels(channel_ids as List[Any]) as ImageHandle
  return wrap(Vision.call_op("image.merge", {"image_ids": channel_ids})).
end

function blend(a as ImageHandle, b as ImageHandle, alpha as Num) as ImageHandle
  return wrap(Vision.call_op("image.blend", {"image_a": a.id, "image_b": b.id, "alpha": alpha})).
end

function draw_rect(img as ImageHandle, x as Int, y as Int, width as Int, height as Int, color as List[Any], thickness as Int) as ImageHandle
  return wrap(Vision.call_op("image.draw_rect", {
    "image_id": img.id, "x": x, "y": y, "width": width, "height": height,
    "color": color, "thickness": thickness, "copy": true
  })).
end

function draw_circle(img as ImageHandle, cx as Int, cy as Int, radius as Int, color as List[Any], thickness as Int) as ImageHandle
  return wrap(Vision.call_op("image.draw_circle", {
    "image_id": img.id, "cx": cx, "cy": cy, "radius": radius,
    "color": color, "thickness": thickness, "copy": true
  })).
end

function draw_line(img as ImageHandle, x1 as Int, y1 as Int, x2 as Int, y2 as Int, color as List[Any], thickness as Int) as ImageHandle
  return wrap(Vision.call_op("image.draw_line", {
    "image_id": img.id, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
    "color": color, "thickness": thickness, "copy": true
  })).
end

function draw_polygon(img as ImageHandle, points as List[Any], color as List[Any], thickness as Int, closed as Bool) as ImageHandle
  return wrap(Vision.call_op("image.draw_polygon", {
    "image_id": img.id, "points": points, "color": color,
    "thickness": thickness, "closed": closed, "copy": true
  })).
end

function draw_text(img as ImageHandle, text as Text, x as Int, y as Int, scale as Num, color as List[Any], thickness as Int) as ImageHandle
  return wrap(Vision.call_op("image.draw_text", {
    "image_id": img.id, "text": text, "x": x, "y": y,
    "scale": scale, "color": color, "thickness": thickness, "copy": true
  })).
end

function stats(img as ImageHandle) as Map[Any, Any]
  return Vision.call_op("image.stats", {"image_id": img.id}).
end

function histogram(img as ImageHandle, channel as Int, bins as Int) as Map[Any, Any]
  return Vision.call_op("image.histogram", {"image_id": img.id, "channel": channel, "bins": bins}).
end

function psnr(a as ImageHandle, b as ImageHandle) as Num
  let res as Map[Any, Any] be Vision.call_op("image.psnr", {"image_a": a.id, "image_b": b.id}).
  return Conversion.expect_num(res["psnr"]).
end

function ssim(a as ImageHandle, b as ImageHandle) as Num
  let res as Map[Any, Any] be Vision.call_op("image.ssim", {"image_a": a.id, "image_b": b.id}).
  return Conversion.expect_num(res["ssim"]).
end
