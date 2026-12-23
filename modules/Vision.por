# Vision: core runtime control, capabilities, GPU/CPU device selection, and local-only privacy.

use JSON.
use Conversion.

native pv_version() as Text.
native pv_call(op as Text, params_json as Text) as Text.
native pv_status() as Text.
native pv_device_info() as Text.
native pv_set_device(device as Text) as Text.
native pv_local_only() as Bool.
native pv_set_privacy(local_only as Bool, network_consent as Bool) as Bool.
native pv_shutdown() as Void.

# Return the POORIA Vision framework version string.
function version() as Text
  return pv_version().
end

# Call a raw backend operation and decode its JSON map result.
function call_op(op as Text, params as Map[Any, Any]) as Map[Any, Any]
  let raw as Text be pv_call(op, JSON.stringify(params)).
  return Conversion.expect_map(JSON.parse(raw)).
end

# Return backend status, OpenCV/NumPy versions, active handles, and feature flags.
function status() as Map[Any, Any]
  return Conversion.expect_map(JSON.parse(pv_status())).
end

# Return CPU and optional GPU execution provider information.
function device_info() as Map[Any, Any]
  return Conversion.expect_map(JSON.parse(pv_device_info())).
end

# Select execution device: "cpu", "auto", "cuda", "opencl", "directml", "coreml", "openvino", "rocm".
# Falls back to CPU honestly when the requested accelerator is unavailable.
function set_device(device as Text) as Map[Any, Any]
  return Conversion.expect_map(JSON.parse(pv_set_device(device))).
end

# Returns true when local-only camera/image privacy mode is active (default: true).
function local_only() as Bool
  return pv_local_only().
end

# Configure privacy mode. Disabling local_only requires explicit network_consent=true.
function set_privacy_mode(keep_local as Bool, network_consent as Bool) as Bool
  return pv_set_privacy(keep_local, network_consent).
end

# Health check ping to the local vision worker.
function ping() as Bool
  let res as Map[Any, Any] be call_op("vision.ping", {}).
  return Conversion.expect_bool(res["pong"]).
end

# Explicitly stop the persistent local worker process and free all handles.
function shutdown() as Void
  pv_shutdown().
end
