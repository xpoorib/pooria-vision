# CPU & Optional GPU Acceleration

POORIA Vision defaults to portable **CPU execution** (`CPUExecutionProvider`) and automatically exposes optional GPU / NPU accelerators when installed in your environment.

## Inspecting available accelerators

```pooria
use Vision.
print(to_text(Vision.device_info())).
```

This reports:
- `available_ort_providers` — ONNX Runtime providers compiled into your installed wheel
- `active_ort_providers` — providers selected for new ONNX sessions
- `opencv_cuda_devices` — CUDA device count reported by OpenCV
- `opencv_opencl_available` / `opencv_opencl_enabled` — OpenCL support status
- `gpu_available` — `true` only when real GPU/CUDA/NPU hardware or provider exists

## Selecting a device

```pooria
Vision.set_device("cpu").       # default, deterministic everywhere
Vision.set_device("auto").      # prefers CUDA -> TensorRT -> ROCm -> DirectML -> CoreML -> OpenVINO -> CPU
Vision.set_device("cuda").      # requests CUDAExecutionProvider (falls back to CPU if absent)
Vision.set_device("opencl").    # enables OpenCV OpenCL (UMat) when compiled in
Vision.set_device("directml").  # Windows GPU via onnxruntime-directml
Vision.set_device("coreml").    # macOS/iOS via CoreMLExecutionProvider
Vision.set_device("openvino").  # Intel CPU/iGPU/NPU via OpenVINOExecutionProvider
```

If a requested provider is unavailable in the installed build, POORIA Vision **never crashes or lies**: it transparently falls back to `CPUExecutionProvider` and returns the actual `active_ort_providers` list.

## Installing GPU ONNX Runtime wheels

- NVIDIA CUDA: `pip install onnxruntime-gpu`
- Windows DirectML: `pip install onnxruntime-directml`
- Intel OpenVINO: `pip install onnxruntime-openvino`
- Apple Silicon CoreML: bundled in macOS `onnxruntime` wheels
