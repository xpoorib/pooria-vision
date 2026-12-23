# Architecture

```text
┌───────────────────────────────────────────────────────────────────┐
│  POORIA Program (.por / .pbc)                                     │
│  use Vision. Image. Filter. Segment. Feature. VisionCam.          │
│      Geometry. Scan. Detect. Integrate.                           │
└───────────────────────────────┬───────────────────────────────────┘
                                │ embedded via pooria-language/tools/embed.py
┌───────────────────────────────▼───────────────────────────────────┐
│  pooria-vision binary (C11)                                       │
│  • Unmodified pinned pooria-language VM (b52ee819)                │
│  • cli/main.c (wraps por_cli_main + graceful shutdown)            │
│  • runtime/pv_bridge.c (native_find override + local privacy      │
│    guard + SIGPIPE-safe anonymous pipe RPC)                       │
│  • runtime/pv_backend.h (C vtable for future direct C++ OpenCV)   │
└───────────────────────────────┬───────────────────────────────────┘
                                │ stdin / stdout anonymous OS pipes
                                │ (NO TCP/HTTP sockets!)
┌───────────────────────────────▼───────────────────────────────────┐
│  Persistent Backend Worker (backend/pooria_vision_engine/)        │
│  • HandleStore: images, captures, writers, subtractors, trackers, │
│    iou_trackers, ONNX sessions, camera calibrations               │
│  • OpenCV 5.x + NumPy + ONNX Runtime + optional RapidOCR / MP     │
└───────────────────────────────────────────────────────────────────┘
```

## Key design choices

1. **Zero fork of `pooria-language`**: Like `pooria-game`, `Makefile` and `CMakeLists.txt` compile `src/natives.c` with `-Dnative_find=por_core_native_find` and `src/cli.c` with `-Dmain=por_cli_main`, linking the pinned upstream commit (`scripts/fetch-pooria.py`) unchanged.
2. **In-memory handles, zero pixel serialization**: Loaded images, video streams, trackers, and ONNX Runtime sessions live inside `EngineState` behind monotonic integer IDs (`HandleStore`). Only compact metadata and detection results cross the pipe.
3. **Graceful error mapping**: Backend `VisionError(kind, message)` responses raise real catchable POORIA `Error` values via `vm_raise_msg(vm, kind, message)` usable with `attempt ... rescue e as Error ... end`.
4. **Drop-in native C++ upgrade path**: `runtime/pv_backend.h` defines `PvBackend` (`start`, `call`, `stop`) so embedded, console, or mobile targets can link direct C++ `libopencv` + `libonnxruntime` behind the identical POORIA module surface.
5. **Dual-mode portability**: Modules are embedded into `./pooria-vision` for zero-config execution AND shipped with `pooria.json` for standard package discovery.
