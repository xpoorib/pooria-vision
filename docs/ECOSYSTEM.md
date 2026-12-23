# POORIA Ecosystem Integration

`modules/Integrate.por` provides local-only adapters aligned with the actual POORIA ecosystem repositories inspected during development:

## POORIA AI (`xpoorib/pooria-ai`)
`pooria-ai` represents chat messages as `{"role": Text, "content": Text}` maps (see `AI.message`).
```pooria
use Integrate.
let msg as Map[Any, Any] be Integrate.ai_message("Describe detected objects:", det_result).
```
Only structured metadata JSON is placed in `content`. No image bytes leave the machine.

## POORIA Mobile (`xpoorib/pooria-mobile`)
`pooria-mobile` uses host effects (`camera.capture`) returning `{path, width, height, size_bytes}` in `Mobile.services()`.
```pooria
use Integrate.
let fx as Map[Any, Any] be Integrate.mobile_camera_effect("shot").
# On the next event run after the Android host captures locally:
let img as ImageHandle be Integrate.mobile_load_capture(services, "shot").
```

## POORIA Game (`xpoorib/pooria-game`)
`pooria-game` uses `Rect { x, y, width, height }` and loads PNG textures via `Texture.load(path)`.
```pooria
use Integrate.
let r as Map[Any, Any] be Integrate.game_rect(box).
let tex_info as Map[Any, Any] be Integrate.game_export_texture(img, "assets/overlay.png").
```

## POORIA XR (`xpoorib/pooria-xr`)
`pooria-xr` is currently an early placeholder repository with no public API yet. POORIA Vision provides a versioned spatial pose packet schema (`pooria.xr.pose.v1`) combining `VisionCam.solve_pnp` / `Geometry.estimate_marker_pose` outputs with frame dimensions:
```pooria
use Integrate.
let packet as Map[Any, Any] be Integrate.xr_pose_packet(marker_id, pose, img.width, img.height).
```
