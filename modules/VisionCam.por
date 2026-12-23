# VisionCam: camera & video capture, video writing, calibration, undistortion, and PnP.
# Named VisionCam to avoid colliding with pooria-game's 2D Camera module.

use Vision.
use Image.
use Conversion.

type CaptureHandle { id as Int, width as Int, height as Int, fps as Num, frame_count as Int }

function wrap_capture(meta as Map[Any, Any]) as CaptureHandle
  return CaptureHandle {
    id: Conversion.expect_int(meta["id"]),
    width: Conversion.expect_int(meta["width"]),
    height: Conversion.expect_int(meta["height"]),
    fps: Conversion.expect_num(meta["fps"]),
    frame_count: Conversion.expect_int(meta["frame_count"])
  }.
end

function list_devices() as Map[Any, Any]
  return Vision.call_op("camera.list_devices", {}).
end

function open_device(index as Int) as CaptureHandle
  return wrap_capture(Vision.call_op("camera.open_device", {"index": index})).
end

function open_device_mode(index as Int, width as Int, height as Int, fps as Num) as CaptureHandle
  return wrap_capture(Vision.call_op("camera.open_device", {
    "index": index, "width": width, "height": height, "fps": fps
  })).
end

function open_video(path as Text) as CaptureHandle
  return wrap_capture(Vision.call_op("camera.open_video", {"path": path})).
end

# Returns {"ok": bool, "eof": bool, "frame_index": int, "image": meta_or_nil}.
function read(cap as CaptureHandle) as Map[Any, Any]
  return Vision.call_op("camera.read", {"capture_id": cap.id}).
end

function seek(cap as CaptureHandle, frame_index as Int) as Map[Any, Any]
  return Vision.call_op("camera.seek", {"capture_id": cap.id, "frame_index": frame_index}).
end

function set_resolution(cap as CaptureHandle, width as Int, height as Int) as CaptureHandle
  return wrap_capture(Vision.call_op("camera.set_resolution", {
    "capture_id": cap.id, "width": width, "height": height
  })).
end

function info(cap as CaptureHandle) as Map[Any, Any]
  return Vision.call_op("camera.info", {"capture_id": cap.id}).
end

function release(cap as CaptureHandle) as Bool
  let res as Map[Any, Any] be Vision.call_op("camera.release", {"capture_id": cap.id}).
  return Conversion.expect_bool(res["released"]).
end

function writer_open(path as Text, width as Int, height as Int, fps as Num, codec as Text) as Int
  let res as Map[Any, Any] be Vision.call_op("writer.open", {
    "path": path, "width": width, "height": height, "fps": fps, "codec": codec
  }).
  return Conversion.expect_int(res["id"]).
end

function writer_write(writer_id as Int, frame as ImageHandle) as Bool
  let res as Map[Any, Any] be Vision.call_op("writer.write", {"writer_id": writer_id, "image_id": frame.id}).
  return Conversion.expect_bool(res["ok"]).
end

function writer_release(writer_id as Int) as Bool
  let res as Map[Any, Any] be Vision.call_op("writer.release", {"writer_id": writer_id}).
  return Conversion.expect_bool(res["released"]).
end

function calibrate_chessboard(image_ids as List[Any], cols as Int, rows as Int, square_size as Num) as Map[Any, Any]
  return Vision.call_op("camera.calibrate_chessboard", {
    "image_ids": image_ids, "cols": cols, "rows": rows, "square_size": square_size
  }).
end

function calibration_save(calibration_id as Int, path as Text) as Map[Any, Any]
  return Vision.call_op("camera.calibration_save", {"calibration_id": calibration_id, "path": path}).
end

function calibration_load(path as Text) as Map[Any, Any]
  return Vision.call_op("camera.calibration_load", {"path": path}).
end

function undistort(img as ImageHandle, calibration_id as Int) as ImageHandle
  return Image.wrap(Vision.call_op("camera.undistort", {
    "image_id": img.id, "calibration_id": calibration_id
  })).
end

function solve_pnp(object_points as List[Any], image_points as List[Any], calibration_id as Int) as Map[Any, Any]
  return Vision.call_op("camera.solve_pnp", {
    "object_points": object_points, "image_points": image_points, "calibration_id": calibration_id
  }).
end

function project_points(object_points as List[Any], rvec as List[Any], tvec as List[Any], calibration_id as Int) as Map[Any, Any]
  return Vision.call_op("camera.project_points", {
    "object_points": object_points, "rvec": rvec, "tvec": tvec, "calibration_id": calibration_id
  }).
end
