"""Central Hot-Reloadable Tuning & Hardware QoS Configuration for Shamela 5-Tier OCR Pro.

Reads `ocr_tuning.json` automatically (with mtime caching so edits take effect immediately
without restarting Shamela) and provides Win32 EcoQoS / Thread-Director unthrottling so
hybrid Intel 12th/13th/14th-Gen P-cores boost to full clock speed when feeding the GPU.
"""
from __future__ import annotations

import copy
import ctypes
import json
import os
import threading
from contextvars import ContextVar
from pathlib import Path
from typing import Any

_BASE_DIR = Path(__file__).resolve().parent
TUNING_JSON_PATH = _BASE_DIR / "ocr_tuning.json"

_DEFAULT_CONFIG: dict[str, Any] = {
    "version": "1.4.0",
    "gpu_acceleration": {
        "power_profile": "max_throughput",
        "disable_windows_ecoqos_throttling": True,
        "vlm_parallel_slots": "auto",
        "vlm_max_parallel_slots_cap": 2,
        "vlm_min_vram_for_2_slots_mib": 4100,
        "vlm_min_vram_for_4b_mib": 3350,
        "vlm_flash_attention": "on",
        "vlm_continuous_batching": True,
        "vlm_context_per_slot": 4608,
        "vlm_batch_size": 2048,
        "vlm_ubatch_size": 1024,
        "vlm_mtmd_batch_max_tokens": 4096,
        "vlm_kv_cache_type": "f16",
        "vlm_threads_gen": 6,
        "vlm_threads_batch": 10,
        "vlm_idle_timeout_sec": 180,
        "parallel_region_vlm": True,
        "fast_png_compress_level": 1,
        "onnx_dml_line_detector_in_hybrid": True,
        "onnx_cpu_threads": 4,
        "opencv_threads_per_worker": 2,
        "cpu_prefetch_workers": "auto",
        "max_inflight_pages": 5,
        "worker_stall_timeout_sec": 900,
        "worker_restart_limit": 2,
        "battery_prefetch_cap": 3,
        "async_db_writer": True,
        "vlm_max_target_dpi": 480,
        "vlm_max_diacritic_micro_sharpen": True,
    },
    "manuscript_filter": {
        "enabled": True,
        "sensitivity": "strict_safe",
        "omit_from_exported_txt": True,
        "library_page_placeholder": "",
        "always_extract_pages": [],
        "always_skip_pages": [],
        "appendix_context_window_pages": 8,
        "thresholds": {
            "min_digital_body_arabic_letters_veto": 210,
            "min_folio_lines": 6,
            "min_raw_midtone_ratio": 0.105,
            "min_appendix_midtone_ratio": 0.065,
            "min_inset_plate_midtone_ratio": 0.145,
            "max_folio_median_conf": 78.5,
            "max_folio_p85_conf": 84.8,
            "max_folio_hi87_ratio": 0.065,
            "max_folio_valley_ratio": 0.155,
        },
    },
}

_LOCK = threading.RLock()
_CACHED_MTIME_NS: int = -1
_CACHED_CONFIG: dict[str, Any] | None = None
_QOS_APPLIED = False


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if str(k).startswith("_"):
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def get_config(force_reload: bool = False) -> dict[str, Any]:
    """Return merged tuning dictionary, hot-reloading automatically whenever `ocr_tuning.json` changes."""
    global _CACHED_MTIME_NS, _CACHED_CONFIG
    with _LOCK:
        try:
            if TUNING_JSON_PATH.is_file():
                st = TUNING_JSON_PATH.stat()
                mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
                if force_reload or _CACHED_CONFIG is None or mtime_ns != _CACHED_MTIME_NS:
                    raw = json.loads(TUNING_JSON_PATH.read_text(encoding="utf-8-sig"))
                    if isinstance(raw, dict):
                        _CACHED_CONFIG = _deep_merge(_DEFAULT_CONFIG, raw)
                    else:
                        _CACHED_CONFIG = copy.deepcopy(_DEFAULT_CONFIG)
                    _CACHED_MTIME_NS = mtime_ns
            elif _CACHED_CONFIG is None:
                _CACHED_CONFIG = copy.deepcopy(_DEFAULT_CONFIG)
        except Exception:
            if _CACHED_CONFIG is None:
                _CACHED_CONFIG = copy.deepcopy(_DEFAULT_CONFIG)

        cfg = copy.deepcopy(_CACHED_CONFIG)

    # Respect explicit runtime environment overrides
    env_skip = os.environ.get("SHAMELA_OCR_SKIP_MANUSCRIPTS", "").strip().lower()
    if env_skip in ("1", "true", "yes", "on"):
        cfg["manuscript_filter"]["enabled"] = True
    elif env_skip in ("0", "false", "no", "off"):
        cfg["manuscript_filter"]["enabled"] = False

    env_prof = os.environ.get("SHAMELA_OCR_GPU_PROFILE", "").strip().lower()
    if env_prof in ("max_throughput", "balanced", "conservative"):
        cfg["gpu_acceleration"]["power_profile"] = env_prof

    return cfg


def update_config_fields(patch: dict[str, Any]) -> dict[str, Any]:
    """Safely persist partial updates to `ocr_tuning.json` and refresh in-memory cache."""
    with _LOCK:
        existing: dict[str, Any] = {}
        if TUNING_JSON_PATH.is_file():
            try:
                loaded = json.loads(TUNING_JSON_PATH.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}
        merged_disk = _deep_merge(_deep_merge(_DEFAULT_CONFIG, existing), patch)
        if "_comment_ar" in existing:
            merged_disk = {"_comment_ar": existing["_comment_ar"], **merged_disk}
        tmp_p = TUNING_JSON_PATH.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(merged_disk, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(str(tmp_p), str(TUNING_JSON_PATH))
    return get_config(force_reload=True)


def unlock_high_performance_qos(handle: int | None = None) -> None:
    """Disable Windows 11 EcoQoS / background power throttling on current or child process.

    Prevents Intel Thread Director on 12th/13th/14th-Gen hybrid CPUs from pinning
    background OCR & VLM feeder threads onto 1.9 GHz E-cores, unlocking full P-core turbo!
    """
    global _QOS_APPLIED
    if os.name != "nt":
        return
    cfg = get_config()
    gpu_cfg = cfg.get("gpu_acceleration") or {}
    if not gpu_cfg.get("disable_windows_ecoqos_throttling", True):
        return
    battery = on_battery()
    if handle is None and _QOS_APPLIED == (battery, gpu_cfg.get("power_profile")):
        return

    try:
        k32 = ctypes.windll.kernel32

        class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
            _fields_ = [
                ("Version", ctypes.c_uint32),
                ("ControlMask", ctypes.c_uint32),
                ("StateMask", ctypes.c_uint32),
            ]

        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessInformation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        k32.SetProcessInformation.restype = ctypes.c_int
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass.restype = ctypes.c_int

        target_h = ctypes.c_void_p(handle) if handle is not None else ctypes.c_void_p(k32.GetCurrentProcess())

        # PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1, StateMask = 0x0 (High Performance / No EcoQoS)
        state = PROCESS_POWER_THROTTLING_STATE(Version=1, ControlMask=0 if battery else 1, StateMask=0x0)
        k32.SetProcessInformation(
            target_h,
            4,  # ProcessPowerThrottling
            ctypes.byref(state),
            ctypes.sizeof(state),
        )

        prof = str(gpu_cfg.get("power_profile") or "max_throughput").lower()
        # ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000, NORMAL_PRIORITY_CLASS = 0x00000020
        prio = 0x00008000 if prof == "max_throughput" and not battery else 0x00000020
        k32.SetPriorityClass(target_h, prio)
        if handle is None:
            _QOS_APPLIED = (battery, gpu_cfg.get("power_profile"))
    except Exception:
        pass


def ensure_worker_thread_performance() -> None:
    """Ensure current worker thread runs at NORMAL/ABOVE_NORMAL priority (never throttled to E-cores)."""
    if os.name != "nt":
        return
    cfg = get_config()
    prof = str((cfg.get("gpu_acceleration") or {}).get("power_profile") or "max_throughput").lower()
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        k32.SetThreadPriority.restype = ctypes.c_int
        # THREAD_PRIORITY_NORMAL = 0, THREAD_PRIORITY_BELOW_NORMAL = -1 (only if conservative)
        t_prio = -1 if prof == "conservative" else 0
        k32.SetThreadPriority(ctypes.c_void_p(k32.GetCurrentThread()), t_prio)
    except Exception:
        pass


def on_battery() -> bool:
    if os.name != "nt":
        return False
    # SYSTEM_POWER_STATUS begins with ACLineStatus (0 offline, 255 unknown).
    status = (ctypes.c_ubyte * 12)()
    try:
        return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))) and status[0] == 0
    except (AttributeError, OSError):
        return False


# Selection is scoped to each call, including direct extract() outside a batch.
active_mode = ContextVar("ocr_mode", default="auto")


def cpu_only(mode=None):
    return (mode or active_mode.get()) in ("cpu_fast", "fast") or os.getenv("OCR_CPU") == "1"


def available_cpus():
    cores = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        cores = min(cores, len(os.sched_getaffinity(0)))
    elif os.name == "nt":
        mask, system = ctypes.c_size_t(), ctypes.c_size_t()
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                                  ctypes.POINTER(ctypes.c_size_t)]
        if kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(system)):
            cores = min(cores, mask.value.bit_count())
    return max(1, cores)


def available_memory_mib():
    """Physical and commit headroom on Windows, with conservative fallback."""
    try:
        if os.name == "nt":
            status = (ctypes.c_ulonglong * 8)()
            status[0] = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(status):
                return min(status[2], status[4]) // (1024 * 1024)
        else:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1024 * 1024)
    except (AttributeError, OSError, ValueError):
        pass
    return 2048


def compute_optimal_prefetch_workers(mode: str, free_ram_mib: int) -> int:
    """Bound page preparation by available CPU, RAM and power profile."""
    cfg = get_config()
    gpu_cfg = cfg.get("gpu_acceleration") or {}
    cpu_logical = available_cpus()
    if cpu_only(mode):
        # Share weights across native workers. Reserve memory for the UI and OS.
        ram_cap = max(1, (free_ram_mib - 1024) // 640)
        cap = max(1, int(gpu_cfg.get("max_inflight_pages") or 4))
        requested = gpu_cfg.get("cpu_prefetch_workers")
        if isinstance(requested, int) and requested > 0:
            cap = min(cap, requested)
        if gpu_cfg.get("power_profile") == "conservative":
            cap = 1
        if on_battery():
            cap = min(cap, max(1, int(gpu_cfg.get("battery_prefetch_cap") or 3)))
        return max(1, min(cap, ram_cap, (cpu_logical + 1) // 2, 8))

    raw_pref = gpu_cfg.get("cpu_prefetch_workers", "auto")
    if isinstance(raw_pref, int) and raw_pref >= 1:
        wanted = raw_pref
    else:
        prof = str(gpu_cfg.get("power_profile") or "max_throughput").lower()
        if prof == "conservative":
            wanted = 1
        elif prof == "balanced":
            wanted = max(2, min(3, cpu_logical // 4))
        else:
            # One extra prepared page for irregular CPU work in hybrid mode.
            bonus = int(mode in ("auto", "smart_hybrid") and cpu_logical >= 12)
            wanted = max(1, min(5, cpu_logical // 3 + bonus))

    # Bound safely by available RAM (~750 MiB worst-case transient 480 DPI working buffer per worker)
    ram_cap = max(1, (free_ram_mib - 1700) // 750)
    max_inflight = max(1, int(gpu_cfg.get("max_inflight_pages") or 4))
    if on_battery():
        wanted = min(wanted, max(1, int(gpu_cfg.get("battery_prefetch_cap", 3))))
    return max(1, min(wanted, ram_cap, max_inflight, cpu_logical, 8))
