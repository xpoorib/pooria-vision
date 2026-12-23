# API Reference

All ten modules are embedded into the `pooria-vision` binary and can be imported directly with `use <Module>.`.

## `Vision`
- `version() -> Text`
- `ping() -> Bool`
- `status() -> Map[Any, Any]` — OpenCV/NumPy versions, active handles, privacy state, device info, live feature flags.
- `device_info() -> Map[Any, Any]`
- `set_device(device: Text) -> Map[Any, Any]` — `"cpu"`, `"auto"`, `"cuda"`, `"opencl"`, `"directml"`, `"coreml"`, `"openvino"`, `"rocm"`.
- `local_only() -> Bool` (default `true`)
- `set_privacy_mode(keep_local: Bool, network_consent: Bool) -> Bool`
- `call_op(op: Text, params: Map[Any, Any]) -> Map[Any, Any]`
- `shutdown() -> Void`

## `Image`
Record: `type ImageHandle { id as Int, width as Int, height as Int, channels as Int, dtype as Text }`
- I/O & lifecycle: `load`, `load_mode`, `save`, `save_quality`, `create`, `blank`, `clone`, `release`, `release_all`, `info`
- Pixels: `get_pixel`, `set_pixel`
- Geometry: `resize`, `resize_mode`, `crop`, `rotate`, `flip`, `pad`
- Color & blending: `convert_color`, `to_gray`, `split_channels`, `merge_channels`, `blend`
- Drawing: `draw_rect`, `draw_circle`, `draw_line`, `draw_polygon`, `draw_text`
- Analysis: `stats`, `histogram`, `psnr`, `ssim`

## `Filter`
- Smoothing & custom kernels: `blur`, `gaussian_blur`, `median_blur`, `bilateral`, `convolve`, `sharpen`, `emboss`
- Morphology: `morph(img, op, ksize, iterations)` (`erode`, `dilate`, `open`, `close`, `gradient`, `tophat`, `blackhat`)
- Gradients & edges: `sobel`, `scharr`, `laplacian`, `canny`, `auto_canny`

## `Segment`
- `threshold`, `otsu`, `adaptive_threshold`, `in_range`, `connected_components`, `contours`, `kmeans`, `grabcut`, `watershed`, `mask_apply`

## `Feature`
- Keypoints & matching: `detect(img, algo, max_features)`, `match(a, b, algo, ratio)`, `homography(matches, ransac_threshold)`
- Optical flow: `optical_flow_sparse(prev, curr, max_points)`, `optical_flow_dense(prev, curr, visualize)`
- Motion: `bg_subtractor_create`, `bg_subtractor_apply`, `bg_subtractor_release`, `motion_detect`
- Matching & tracking: `template_match`, `tracker_create` (`csrt`/`kcf`/`mil`), `tracker_update`, `tracker_release`, `iou_tracker_create`, `iou_tracker_update`, `iou_tracker_release`

## `VisionCam`
Named `VisionCam` to avoid colliding with `pooria-game`'s 2D `Camera` module.
Record: `type CaptureHandle { id as Int, width as Int, height as Int, fps as Num, frame_count as Int }`
- Capture: `list_devices`, `open_device`, `open_device_mode`, `open_video`, `read`, `seek`, `set_resolution`, `info`, `release`
- Writer: `writer_open`, `writer_write`, `writer_release`
- Calibration & 3D: `calibrate_chessboard`, `calibration_save`, `calibration_load`, `undistort`, `solve_pnp`, `project_points`

## `Geometry`
- Warps & document scan: `get_perspective_transform`, `warp_perspective`, `warp_affine`, `four_point_transform`, `detect_document_quad`
- Fiducial markers: `generate_marker`, `detect_markers`, `estimate_marker_pose` (`4x4_50..250`, `5x5_50..250`, `6x6_50..250`, `apriltag_16h5`, `apriltag_36h11`)

## `Scan`
- `capabilities`, `decode_qr`, `generate_qr`, `decode_barcodes`, `ocr_text`

## `Detect`
- `capabilities`
- `faces(img, options)` — anonymous face detection (Haar built-in, or YuNet ONNX with `model_path`). Identity recognition disabled by default.
- `objects(img, options)` — `"hog_person"` (built-in) or `"onnx"` (requires valid `model_path` or `model_id`).
- `hands(img, options)` — MediaPipe `HandLandmarker` (with `.task` model) or explicit `"contour_heuristic"` (`ml_landmarks: false`).
- `pose(img, options)` — MediaPipe `PoseLandmarker` (honestly returns `available: false` when no `.task` model is supplied).
- Offline ML: `inference_load`, `inference_info`, `inference_run_image`, `inference_run_tensors`, `inference_release`

## `Integrate`
- `ai_message(prompt_text, vision_result)` — structured metadata message compatible with `pooria-ai`.
- `mobile_camera_effect(effect_id)` / `mobile_load_capture(services, effect_id)` — matches `pooria-mobile`'s `camera.capture` protocol.
- `game_rect(box)` / `game_export_texture(img, path)` — matches `pooria-game`'s `Rect` and RGBA PNG `Texture.load`.
- `xr_pose_packet(marker_id, pose, frame_width, frame_height)` — `pooria.xr.pose.v1` spatial packet for `pooria-xr`.
