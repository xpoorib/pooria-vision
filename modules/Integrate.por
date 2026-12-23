# Integrate: adapters for POORIA AI, POORIA Mobile, POORIA Game, and POORIA XR.
# All adapters stay 100% local and never transmit images over the network.

use JSON.
use Conversion.
use Image.

# Build a structured user message compatible with pooria-ai's AI.message(role, content).
# Only structured metadata is serialized — raw image bytes are never uploaded automatically.
function ai_message(prompt_text as Text, vision_result as Map[Any, Any]) as Map[Any, Any]
  let content as Text be prompt_text + "\n" + JSON.stringify(vision_result).
  return {"role": "user", "content": content}.
end

# Build an effect map matching pooria-mobile's Mobile.fx(id, "camera.capture", {}) protocol.
function mobile_camera_effect(effect_id as Text) as Map[Any, Any]
  return {"id": effect_id, "type": "camera.capture", "args": {}}.
end

# Parse a camera.capture result from pooria-mobile's services map and load it locally.
function mobile_load_capture(services as Map[Any, Any], effect_id as Text) as ImageHandle
  let entry as Map[Any, Any] be Conversion.expect_map(services[effect_id]).
  let path as Text be Conversion.expect_text(entry["path"]).
  return Image.load(path).
end

# Convert a detection box map into pooria-game's Rect-compatible shape.
function game_rect(box as Map[Any, Any]) as Map[Any, Any]
  return {
    "x": Conversion.expect_num(box["x"]),
    "y": Conversion.expect_num(box["y"]),
    "width": Conversion.expect_num(box["width"]),
    "height": Conversion.expect_num(box["height"])
  }.
end

# Export an image as RGBA PNG ready for pooria-game's Texture.load(path).
function game_export_texture(img as ImageHandle, path as Text) as Map[Any, Any]
  let out as ImageHandle be img.
  if img.channels == 3 then
    set out to Image.convert_color(img, "bgr2bgra").
  else if img.channels == 1 then
    set out to Image.convert_color(img, "gray2bgra").
  end
  let saved as Map[Any, Any] be Image.save(out, path).
  if out.id != img.id then
    Image.release(out).
  end
  return {
    "path": path,
    "width": img.width,
    "height": img.height,
    "bytes": Conversion.expect_int(saved["bytes"])
  }.
end

# Format a 6-DoF marker/PnP pose + calibration into a spatial tracking packet for pooria-xr.
function xr_pose_packet(marker_id as Int, pose as Map[Any, Any], frame_width as Int, frame_height as Int) as Map[Any, Any]
  return {
    "schema": "pooria.xr.pose.v1",
    "marker_id": marker_id,
    "tracking": Conversion.expect_bool(pose["ok"]),
    "rvec": pose["rvec"],
    "tvec": pose["tvec"],
    "frame": {"width": frame_width, "height": frame_height}
  }.
end
