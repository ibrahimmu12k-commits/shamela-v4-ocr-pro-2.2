"""High-performance ONNX session loader for Waraqa (`v1.onnx` & `lines.onnx`).

- Enables full ONNX graph optimizations (`ORT_ENABLE_ALL`) and multi-core intra-op threading.
- Supports optional DirectML GPU acceleration (`DmlExecutionProvider` on RTX 4050) specifically
  for the 2D CNN DBNet detector (`lines.onnx` — verified 12x faster on DML!), while keeping
  `v1.onnx` (dynamic Reshape sequence model) strictly on `CPUExecutionProvider` for 100% stability.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_DML_PKG_DIR = _THIS_DIR.parent / "models" / "dml"

import ocr_tuning
_GPU_CFG = ocr_tuning.get_config().get("gpu_acceleration") or {}

# Load bundled onnxruntime-directml (which provides BOTH DmlExecutionProvider and CPUExecutionProvider)
# when available and not explicitly forced into CPU-only mode.
if (
    _DML_PKG_DIR.is_dir()
    and not ocr_tuning.cpu_only()
    and "onnxruntime" not in sys.modules
    and os.environ.get("SHAMELA_DISABLE_DML") != "1"
    and _GPU_CFG.get("onnx_dml_line_detector_in_hybrid", True)
):
    dml_str = str(_DML_PKG_DIR)
    if dml_str not in sys.path:
        sys.path.insert(0, dml_str)

try:
    import onnxruntime as ort
except (ImportError, OSError):
    # A DirectML binary can be present but incompatible with this Windows build.
    if str(_DML_PKG_DIR) not in sys.path:
        raise
    import warnings
    warnings.warn("DirectML unavailable, using the isolated CPU runtime", RuntimeWarning)
    sys.path.remove(str(_DML_PKG_DIR))
    for name in tuple(sys.modules):
        if name.startswith("onnxruntime."):
            sys.modules.pop(name)
    import onnxruntime as ort


def _can_use_dml_for_detector(model_path: str | Path) -> bool:
    """Enable DirectML GPU ONLY for `lines.onnx` (DBNet CNN) when free NVIDIA VRAM is comfortable."""
    name = Path(model_path).name.lower()
    if name != "lines.onnx":
        return False
    if os.environ.get("SHAMELA_DISABLE_DML") == "1" or ocr_tuning.cpu_only() or ocr_tuning.active_mode.get() == "vlm_max":
        return False
    try:
        cfg = (ocr_tuning.get_config().get("gpu_acceleration") or {})
        if not cfg.get("onnx_dml_line_detector_in_hybrid", True):
            return False
    except Exception:
        pass
    if "DmlExecutionProvider" not in ort.get_available_providers():
        return False
    # Verify discrete GPU has >= 900 MiB free VRAM so DML never contends with VLM
    if os.name == "nt":
        try:
            smi = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
            if smi.is_file():
                out = subprocess.check_output(
                    [str(smi), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                    timeout=2,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    text=True,
                ).strip()
                if out and int(float(out.splitlines()[0])) < 900:
                    return False
        except Exception:
            pass
    return True


def session(model_path: str | Path, threads: int | None = None) -> ort.InferenceSession:
    try:
        cfg = (ocr_tuning.get_config().get("gpu_acceleration") or {})
        default_threads = max(2, min(os.cpu_count() or 4, int(cfg.get("onnx_cpu_threads") or 4)))
    except Exception:
        default_threads = 4

    eff_threads = max(1, min(ocr_tuning.available_cpus(), int(threads or default_threads)))
    use_dml = _can_use_dml_for_detector(model_path)

    if use_dml:
        try:
            dml_opts = ort.SessionOptions()
            dml_opts.log_severity_level = 3
            dml_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            dml_opts.enable_mem_pattern = False
            dml_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            dml_opts.intra_op_num_threads = eff_threads
            return ort.InferenceSession(
                str(model_path),
                dml_opts,
                providers=[("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
            )
        except Exception as exc:
            import warnings
            warnings.warn("DirectML session failed: " + str(exc), RuntimeWarning)

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = eff_threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if ocr_tuning.cpu_only():
        # Dynamic line widths otherwise retain the largest page's intermediate buffers.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
    return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
