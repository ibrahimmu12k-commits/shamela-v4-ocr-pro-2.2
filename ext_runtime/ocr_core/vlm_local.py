"""Local Nuqta inference using llama-server, Vulkan and bounded concurrent slots."""
from __future__ import annotations

import atexit
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
import http.client
import io
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

try:
    from nuqta.preprocess import is_page, plain, prepare
    from nuqta.text import clean, trim_loops
    _IMPORT_ERROR = None
except (ImportError, OSError, RuntimeError) as exc:
    _IMPORT_ERROR = str(exc)

import ocr_tuning

_BASE_DIR = Path(__file__).resolve().parent
_EXT_ROOT = _BASE_DIR.parent
_LLAMA_DIR = _EXT_ROOT / "bin" / "llama"
_LLAMA_SERVER_EXE = _LLAMA_DIR / "llama-server.exe"
_NUQTA_DIR = _BASE_DIR / "models" / "nuqta"

MODEL_4B_GGUF = _NUQTA_DIR / "nuqta-ocr-4b-Q4_K_M.gguf"
MMPROJ_4B_GGUF = _NUQTA_DIR / "nuqta-ocr-4b-mmproj-f16.gguf"
MODEL_08B_GGUF = _NUQTA_DIR / "nuqta-ocr-0.8b-Q4_K_M.gguf"
MMPROJ_08B_GGUF = _NUQTA_DIR / "nuqta-ocr-0.8b-mmproj-f16.gguf"

STRICT_VERBATIM_PROMPT = (
    "Transcribe the Arabic text in this image exactly as written. "
    "Include only the diacritics (tashkeel) that are visible in the image."
)

DEFAULT_IDLE_TIMEOUT_SEC = float(
    os.environ.get(
        "SHAMELA_VLM_IDLE_SEC",
        str((ocr_tuning.get_config().get("gpu_acceleration") or {}).get("vlm_idle_timeout_sec", 180)),
    )
)

_VK_CACHE_LOCK = threading.Lock()
_VK_DEVICES_CACHE: tuple[float, list[dict[str, Any]]] | None = None


def _short_path(path: Path) -> str:
    s = str(path)
    if os.name != "nt" or s.isascii():
        return s
    try:
        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(s, buf, 1024)
        if 0 < n < 1024 and buf.value:
            return buf.value
    except Exception:
        pass
    return s


def _free_system_ram_mib():
    return ocr_tuning.available_memory_mib()


def _query_nvidia_free_vram_mib() -> tuple[int, str]:
    """Query discrete NVIDIA GPU free VRAM in MiB and GPU name via nvidia-smi."""
    if os.name != "nt":
        return 0, ""
    try:
        smi = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
        exe = str(smi) if smi.is_file() else "nvidia-smi"
        cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.check_output(
            [exe, "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"],
            timeout=3,
            creationflags=cflags,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).strip()
        if out:
            first = out.splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 2:
                return int(float(parts[1])), parts[0]
    except Exception:
        pass
    return 0, ""


def detect_vulkan_devices(use_cache: bool = True) -> list[dict[str, Any]]:
    """Enumerate Vulkan devices reported by `llama-server.exe --list-devices`."""
    global _VK_DEVICES_CACHE
    if not _LLAMA_SERVER_EXE.is_file():
        return []
    now = time.monotonic()
    with _VK_CACHE_LOCK:
        if use_cache and _VK_DEVICES_CACHE is not None and (now - _VK_DEVICES_CACHE[0]) < 20.0:
            return list(_VK_DEVICES_CACHE[1])
    try:
        cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.check_output(
            [_short_path(_LLAMA_SERVER_EXE), "--list-devices"],
            cwd=_short_path(_LLAMA_DIR),
            timeout=6,
            creationflags=cflags,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        devices: list[dict[str, Any]] = []
        for raw_ln in out.splitlines():
            ln = raw_ln.strip()
            if ln.startswith("Vulkan") and ":" in ln:
                dev_id, desc = ln.split(":", 1)
                dev_id = dev_id.strip()
                desc = desc.strip()
                free_mib = 0
                total_mib = 0
                if "(" in desc and "MiB" in desc:
                    mem_part = desc.rsplit("(", 1)[-1].rstrip(")")
                    nums = [int(tok) for tok in mem_part.replace(",", " ").split() if tok.isdigit()]
                    if len(nums) >= 2:
                        total_mib, free_mib = nums[0], nums[1]
                    elif len(nums) == 1:
                        total_mib = nums[0]
                is_discrete_nvidia = any(k in desc.upper() for k in ("NVIDIA", "RTX", "GTX", "QUADRO"))
                is_discrete_amd = any(k in desc.upper() for k in ("RADEON RX", "AMD RADEON PRO"))
                devices.append({
                    "id": dev_id,
                    "description": desc,
                    "total_mib": total_mib,
                    "free_mib": free_mib,
                    "is_discrete": is_discrete_nvidia or is_discrete_amd,
                    "is_nvidia": is_discrete_nvidia,
                })
        with _VK_CACHE_LOCK:
            _VK_DEVICES_CACHE = (time.monotonic(), devices)
        return list(devices)
    except Exception:
        return []


def _compute_target_slots(vram_free: int, gpu_cfg: dict[str, Any], is_small_model: bool = False) -> int:
    prof = str(gpu_cfg.get("power_profile") or "max_throughput").lower()
    if prof == "conservative":
        return 1
    cap = max(1, min(4, int(gpu_cfg.get("vlm_max_parallel_slots_cap") or 2)))
    raw_slots = gpu_cfg.get("vlm_parallel_slots", "auto")
    if isinstance(raw_slots, int) and raw_slots >= 1:
        wanted = min(cap, raw_slots)
    else:
        min_2 = int(gpu_cfg.get("vlm_min_vram_for_2_slots_mib") or 4100)
        if is_small_model:
            wanted = 2 if vram_free >= 1850 else 1
        else:
            wanted = 2 if vram_free >= min_2 else 1
    return max(1, min(cap, wanted))


def select_hardware_and_model(
    force_cpu: bool = False,
    prefer_small: bool = False,
    max_slots_override: int | None = None,
) -> dict[str, Any]:
    """Choose optimal (device, ngl, parallel_slots, model_gguf, mmproj_gguf) safely without VRAM OOM."""
    has_4b = MODEL_4B_GGUF.is_file() and MMPROJ_4B_GGUF.is_file()
    has_08b = MODEL_08B_GGUF.is_file() and MMPROJ_08B_GGUF.is_file()
    if not has_4b and not has_08b:
        raise FileNotFoundError(f"لم يتم العثور على أوزان Nuqta GGUF داخل {_NUQTA_DIR}")

    gpu_cfg = ocr_tuning.get_config().get("gpu_acceleration") or {}
    min_4b_vram = int(gpu_cfg.get("vlm_min_vram_for_4b_mib") or 3350)

    free_ram = _free_system_ram_mib()
    vk_devices = [] if force_cpu else detect_vulkan_devices()
    smi_free_mib, smi_name = _query_nvidia_free_vram_mib() if vk_devices else (0, "")

    # Pin strictly to discrete NVIDIA GPU (Vulkan0) so layers NEVER spill onto Intel UHD iGPU (Vulkan1)!
    chosen_vk = None
    for d in vk_devices:
        if d["is_nvidia"]:
            chosen_vk = d
            break
    if chosen_vk is None:
        for d in vk_devices:
            if d["is_discrete"]:
                chosen_vk = d
                break
    if chosen_vk is None and vk_devices:
        chosen_vk = vk_devices[0]

    if chosen_vk is not None:
        vram_free = smi_free_mib if (chosen_vk["is_nvidia"] and smi_free_mib > 0) else chosen_vk["free_mib"]
        dev_id = chosen_vk["id"]
        dev_desc = chosen_vk["description"]

        if has_4b and not prefer_small and vram_free >= min_4b_vram:
            slots = _compute_target_slots(vram_free, gpu_cfg, is_small_model=False)
            if max_slots_override is not None:
                slots = max(1, min(slots, int(max_slots_override)))
            return {
                "backend": "vulkan_gpu",
                "device": dev_id,
                "device_name": dev_desc,
                "ngl": 99,
                "n_slots": slots,
                "flash_attn": str(gpu_cfg.get("vlm_flash_attention") or "on"),
                "model_path": MODEL_4B_GGUF,
                "mmproj_path": MMPROJ_4B_GGUF,
                "model_name": "Nuqta-Arabic-OCR-4B-Q4_K_M",
                "free_vram_mib": vram_free,
                "free_ram_mib": free_ram,
            }
        if has_4b and not prefer_small and vram_free >= 2200 and free_ram >= 4200:
            return {
                "backend": "vulkan_gpu_partial",
                "device": dev_id,
                "device_name": dev_desc,
                "ngl": 24,
                "n_slots": 1,
                "flash_attn": "auto",
                "model_path": MODEL_4B_GGUF,
                "mmproj_path": MMPROJ_4B_GGUF,
                "model_name": "Nuqta-Arabic-OCR-4B-Q4_K_M",
                "free_vram_mib": vram_free,
                "free_ram_mib": free_ram,
            }
        if has_08b and vram_free >= 1050:
            slots = _compute_target_slots(vram_free, gpu_cfg, is_small_model=True)
            if max_slots_override is not None:
                slots = max(1, min(slots, int(max_slots_override)))
            return {
                "backend": "vulkan_gpu",
                "device": dev_id,
                "device_name": dev_desc,
                "ngl": 99,
                "n_slots": slots,
                "flash_attn": str(gpu_cfg.get("vlm_flash_attention") or "on"),
                "model_path": MODEL_08B_GGUF,
                "mmproj_path": MMPROJ_08B_GGUF,
                "model_name": "Nuqta-Arabic-OCR-0.8B-Q4_K_M",
                "free_vram_mib": vram_free,
                "free_ram_mib": free_ram,
            }

    # Safe CPU Fallback
    use_4b_cpu = has_4b and (not has_08b or (not prefer_small and free_ram >= 5200))
    if free_ram < (5200 if use_4b_cpu else 1850):
        raise MemoryError("الذاكرة المتاحة غير كافية لتشغيل Nuqta")
    return {
        "backend": "cpu",
        "device": "none",
        "device_name": "CPU",
        "ngl": 0,
        "n_slots": 1,
        "flash_attn": "auto",
        "model_path": MODEL_4B_GGUF if use_4b_cpu else MODEL_08B_GGUF,
        "mmproj_path": MMPROJ_4B_GGUF if use_4b_cpu else MMPROJ_08B_GGUF,
        "model_name": "Nuqta-Arabic-OCR-4B-Q4_K_M" if use_4b_cpu else "Nuqta-Arabic-OCR-0.8B-Q4_K_M",
        "free_vram_mib": smi_free_mib,
        "free_ram_mib": free_ram,
    }


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _assign_kill_on_close_job_and_unthrottle(pid: int) -> Any:
    """Bind child `llama-server.exe` to a Win32 Job Object AND disable EcoQoS background throttling."""
    if os.name != "nt":
        return None
    try:
        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        k32.CreateJobObjectW.restype = ctypes.c_void_p
        k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        k32.SetInformationJobObject.restype = ctypes.c_int
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        k32.AssignProcessToJobObject.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(f"f{i}", ctypes.c_ulonglong) for i in range(6)]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        configured = k32.SetInformationJobObject(
            ctypes.c_void_p(job),
            9,  # JobObjectExtendedLimitInformation
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not configured:
            k32.CloseHandle(ctypes.c_void_p(job))
            return None
        # PROCESS_SET_INFORMATION (0x0200) | PROCESS_SET_QUOTA (0x0100) | PROCESS_TERMINATE (0x0001)
        access = 0x0200 | 0x0100 | 0x0001
        hproc = k32.OpenProcess(access, False, int(pid))
        if hproc:
            ocr_tuning.unlock_high_performance_qos(int(hproc))
            assigned = k32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(hproc))
            k32.CloseHandle(ctypes.c_void_p(hproc))
            if assigned:
                return job
        k32.CloseHandle(ctypes.c_void_p(job))
    except Exception:
        pass
    return None


def _encode_png_data_url(im: Image.Image) -> str:
    """Lossless fast-PNG encoding (`compress_level=1` -> 7x faster CPU prep, bit-exact pixels)."""
    gpu_cfg = ocr_tuning.get_config().get("gpu_acceleration") or {}
    comp_lvl = max(0, min(6, int(gpu_cfg.get("fast_png_compress_level", 1))))
    rgb = im.convert("RGB") if im.mode != "RGB" else im
    buf = io.BytesIO()
    rgb.save(buf, format="PNG", compress_level=comp_lvl, optimize=False)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class NuqtaVLMManager:
    """Thread-safe Multi-Slot Local `llama-server.exe` Lifecycle & Continuous-Batching Manager."""

    def __init__(self, idle_timeout_sec: float = DEFAULT_IDLE_TIMEOUT_SEC):
        self._lifecycle_lock = threading.RLock()
        self._slot_sem = threading.BoundedSemaphore(1)
        self._active_inferences = 0
        self._active_lock = threading.Lock()
        self._tls = threading.local()
        self._proc: subprocess.Popen | None = None
        self._job_handle: Any = None
        self._port: int = 0
        self._n_slots: int = 1
        self._profile: dict[str, Any] | None = None
        self._last_active: float = 0.0
        self._idle_timeout_sec = max(15.0, float(idle_timeout_sec))
        self._watchdog_started = False
        self._closed = False
        self._pages_served = 0

    @property
    def parallel_slots(self) -> int:
        with self._lifecycle_lock:
            if self._proc is not None and self._proc.poll() is None:
                return max(1, int(self._n_slots))
            try:
                prof = self._profile or select_hardware_and_model()
                return max(1, int(prof.get("n_slots") or 1))
            except Exception:
                return 1

    def status_summary(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            running = self._proc is not None and self._proc.poll() is None
            prof = self._profile or select_hardware_and_model()
            return {
                "available": _LLAMA_SERVER_EXE.is_file() and (MODEL_4B_GGUF.is_file() or MODEL_08B_GGUF.is_file()),
                "running": running,
                "backend": prof.get("backend"),
                "device": prof.get("device"),
                "device_name": prof.get("device_name"),
                "model_name": prof.get("model_name"),
                "n_slots": int(self._n_slots if running else (prof.get("n_slots") or 1)),
                "flash_attn": prof.get("flash_attn", "on"),
                "port": self._port if running else None,
                "pages_served": self._pages_served,
                "free_vram_mib": prof.get("free_vram_mib"),
                "free_ram_mib": prof.get("free_ram_mib"),
            }

    def _is_busy(self) -> bool:
        with self._active_lock:
            return self._active_inferences > 0

    def _start_watchdog_once(self) -> None:
        if self._watchdog_started:
            return
        self._watchdog_started = True

        def _loop():
            while not self._closed:
                time.sleep(15.0)
                with self._lifecycle_lock:
                    if self._proc is not None and self._proc.poll() is None:
                        idle_for = time.monotonic() - self._last_active
                        if idle_for >= self._idle_timeout_sec and not self._is_busy():
                            self._stop_locked()

        t = threading.Thread(target=_loop, name="nuqta-vlm-idle-watchdog", daemon=True)
        t.start()

    def _health_ok(self, timeout: float = 1.2) -> bool:
        if not self._port or self._proc is None or self._proc.poll() is not None:
            return False
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=timeout)
            try:
                conn.request("GET", "/health")
                resp = conn.getresponse()
                resp.read()
                return resp.status == 200
            finally:
                conn.close()
        except Exception:
            return False

    def _ensure_started(self, force_cpu: bool = False, prefer_small: bool = False) -> dict[str, Any]:
        with self._lifecycle_lock:
            # A slow health endpoint while both slots are decoding is not a crash.
            # HTTP requests have their own timeout and retry a stale connection.
            if self._proc is not None and self._proc.poll() is None:
                self._last_active = time.monotonic()
                return self._profile or {}

            self._stop_locked()
            if not _LLAMA_SERVER_EXE.is_file():
                raise FileNotFoundError(f"خادم llama-server.exe غير موجود في {_LLAMA_SERVER_EXE}")

            ocr_tuning.unlock_high_performance_qos()
            gpu_cfg = ocr_tuning.get_config().get("gpu_acceleration") or {}

            # Tiered launch attempts:
            # 1) Multi-slot Flash-Attention GPU Turbo (e.g. 2 slots on RTX 4050)
            # 2) Single-slot GPU fallback (if VRAM suddenly fragmented)
            # 3) Nuqta-0.8B GPU fallback
            # 4) CPU fallback
            attempts: list[tuple[bool, bool, int | None]] = [
                (force_cpu, prefer_small, None),
            ]
            if not force_cpu:
                attempts.append((False, prefer_small, 1))
                if MODEL_08B_GGUF.is_file() and not prefer_small:
                    attempts.append((False, True, 1))
                attempts.append((True, prefer_small, 1))

            # Deduplicate equivalent attempt tuples cleanly
            seen_att: set[tuple[bool, bool, int | None]] = set()
            unique_attempts: list[tuple[bool, bool, int | None]] = []
            for att in attempts:
                if att not in seen_att:
                    seen_att.add(att)
                    unique_attempts.append(att)

            cpu_logical = ocr_tuning.available_cpus()
            t_gen = max(1, min(cpu_logical, int(gpu_cfg.get("vlm_threads_gen") or 6)))
            t_batch = max(t_gen, min(cpu_logical, int(gpu_cfg.get("vlm_threads_batch") or 10)))
            ctx_per_slot = max(4096, int(gpu_cfg.get("vlm_context_per_slot") or 4608))
            batch_sz = max(512, int(gpu_cfg.get("vlm_batch_size") or 2048))
            ubatch_sz = max(256, min(batch_sz, int(gpu_cfg.get("vlm_ubatch_size") or 1024)))
            mtmd_batch = max(2048, int(gpu_cfg.get("vlm_mtmd_batch_max_tokens") or 4096))
            kv_type = str(gpu_cfg.get("vlm_kv_cache_type") or "f16").strip().lower()
            use_cb = bool(gpu_cfg.get("vlm_continuous_batching", True))

            attempted_profiles = set()
            last_err = "تعذر تشغيل خادم Nuqta VLM"
            for try_cpu, try_small, slot_cap in unique_attempts:
                prof = select_hardware_and_model(
                    force_cpu=try_cpu,
                    prefer_small=try_small,
                    max_slots_override=slot_cap,
                )
                n_slots = max(1, int(prof.get("n_slots") or 1))
                key = (prof["device"], prof["ngl"], prof["model_path"], n_slots)
                if key in attempted_profiles:
                    continue
                attempted_profiles.add(key)
                total_ctx = max(8192, n_slots * ctx_per_slot)
                port = _pick_free_local_port()

                cmd = [
                    _short_path(_LLAMA_SERVER_EXE),
                    "-m", _short_path(prof["model_path"]),
                    "--mmproj", _short_path(prof["mmproj_path"]),
                    "--device", str(prof["device"]),
                    "-ngl", str(prof["ngl"]),
                    "-c", str(total_ctx),
                    "-np", str(n_slots),
                    "-b", str(batch_sz),
                    "-ub", str(min(512, ubatch_sz) if slot_cap == 1 else ubatch_sz),
                    "--mtmd-batch-max-tokens", str(mtmd_batch),
                    "-t", str(t_gen),
                    "-tb", str(t_batch),
                    "--image-max-tokens", "4096",
                    "--reasoning-budget", "0",
                    "--temp", "0",
                    "--top-k", "1",
                    "--host", "127.0.0.1",
                    "--port", str(port),
                ]
                if use_cb:
                    cmd.append("-cb")
                fa_mode = str(prof.get("flash_attn") or "auto").lower()
                if fa_mode in ("on", "off", "auto") and prof.get("backend") != "cpu":
                    cmd.extend(["-fa", fa_mode])
                if kv_type in ("q8_0", "q4_0", "f16") and kv_type != "f16":
                    cmd.extend(["-ctk", kv_type, "-ctv", kv_type])

                cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.Popen(
                    cmd,
                    cwd=_short_path(_LLAMA_DIR),
                    stdout=subprocess.DEVNULL,
                    # Never leave an unread log pipe between the server and the worker.
                    stderr=subprocess.DEVNULL,
                    creationflags=cflags,
                )
                job_h = _assign_kill_on_close_job_and_unthrottle(proc.pid)
                self._proc = proc
                self._job_handle = job_h
                self._port = port
                self._n_slots = n_slots
                self._slot_sem = threading.BoundedSemaphore(n_slots)
                self._profile = prof

                # Wait up to 45s for GGUF + mmproj load & Vulkan shader warmup
                deadline = time.monotonic() + 45.0
                ready = False
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    if self._health_ok(timeout=1.0):
                        ready = True
                        break
                    time.sleep(0.28)

                if ready:
                    self._last_active = time.monotonic()
                    self._start_watchdog_once()
                    return prof

                detail = proc.poll()
                if detail is None:
                    detail = "انتهت مهلة الإقلاع"
                last_err = f"فشل إقلاع llama-server ({prof['backend']}, slots={n_slots}): {detail}"
                self._stop_locked()

            raise RuntimeError(last_err)

    def _close_thread_conn(self) -> None:
        conn = getattr(self._tls, "http_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._tls.http_conn = None
            self._tls.http_port = 0

    def _get_thread_conn(self, port: int, timeout_sec: float) -> http.client.HTTPConnection:
        conn = getattr(self._tls, "http_conn", None)
        c_port = getattr(self._tls, "http_port", 0)
        if conn is None or c_port != port:
            self._close_thread_conn()
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_sec)
            self._tls.http_conn = conn
            self._tls.http_port = port
        else:
            conn.timeout = timeout_sec
            if conn.sock is not None:
                conn.sock.settimeout(timeout_sec)
        return conn

    def _stop_locked(self) -> None:
        self._close_thread_conn()
        proc = self._proc
        self._proc = None
        self._port = 0
        self._profile = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except Exception:
                pass
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        if self._job_handle and os.name == "nt":
            try:
                k32 = ctypes.windll.kernel32
                k32.CloseHandle.argtypes = [ctypes.c_void_p]
                k32.CloseHandle.restype = ctypes.c_int
                k32.CloseHandle(ctypes.c_void_p(self._job_handle))
            except Exception:
                pass
            self._job_handle = None

    def shutdown(self) -> None:
        with self._lifecycle_lock:
            self._stop_locked()

    def _post_encoded_payload(
        self,
        raw_bytes: bytes,
        *,
        force_cpu: bool = False,
        timeout_sec: float = 180.0,
    ) -> tuple[str, dict[str, Any]]:
        """Send pre-encoded JSON bytes directly into an available GPU slot via persistent Keep-Alive HTTP."""
        for attempt in range(2):
            with self._lifecycle_lock:
                prof = self._ensure_started(force_cpu=force_cpu)
                sem, port, proc = self._slot_sem, self._port, self._proc
                with self._active_lock:
                    self._active_inferences += 1
            try:
                with sem:
                    if proc is not self._proc or proc.poll() is not None:
                        if attempt == 0:
                            continue
                        raise RuntimeError("توقف خادم التعرف أثناء انتظار الدور")
                    self._last_active = time.monotonic()
                    try:
                        conn = self._get_thread_conn(port, timeout_sec)
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            body=raw_bytes,
                            headers={
                                "Content-Type": "application/json",
                                "Connection": "keep-alive",
                            },
                        )
                        resp = conn.getresponse()
                        body = resp.read()
                        if resp.status != 200:
                            raise RuntimeError(
                                f"HTTP {resp.status}: {body[:260].decode('utf-8', errors='replace')}"
                            )
                        res = json.loads(body.decode("utf-8", errors="replace"))
                        self._last_active = time.monotonic()
                        choice = (res.get("choices") or [{}])[0]
                        if choice.get("finish_reason") == "length":
                            # Invalid reading. Use the existing image/strip retry path.
                            return "", dict(prof)
                        content = (choice.get("message") or {}).get("content") or ""
                        return clean(content), dict(prof)
                    except (
                        json.JSONDecodeError,
                        http.client.HTTPException,
                        ConnectionError,
                        TimeoutError,
                        OSError,
                        RuntimeError,
                    ) as exc:
                        self._close_thread_conn()
                        if attempt == 0:
                            # If server actually crashed (not just a closed keep-alive socket), restart cleanly
                            with self._lifecycle_lock:
                                if proc is self._proc and (
                                    proc.poll() is not None or
                                    (isinstance(exc, TimeoutError) and not self._health_ok(timeout=2.0))
                                ):
                                    self._stop_locked()
                            time.sleep(0.35)
                            continue
                        raise RuntimeError(
                            f"فشل اتصال استدلال VLM ({prof.get('backend')}): {exc}"
                        ) from exc
            finally:
                with self._active_lock:
                    self._active_inferences = max(0, self._active_inferences - 1)
        return "", {}

    def _build_request_bytes(
        self,
        pil_img: Image.Image,
        *,
        prompt: str = STRICT_VERBATIM_PROMPT,
        max_tokens: int = 3584,
        repeat_penalty: float = 1.0,
    ) -> bytes:
        """Encode image + OpenAI chat payload on CPU OUTSIDE the GPU slot lock!"""
        data_url = _encode_png_data_url(pil_img)
        payload = {
            "model": (self._profile or {}).get("model_name", "nuqta-4b"),
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": float(repeat_penalty),
            "repetition_penalty": float(repeat_penalty),
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        return json.dumps(payload).encode("utf-8")

    def _query_once(
        self,
        pil_img: Image.Image,
        *,
        prompt: str = STRICT_VERBATIM_PROMPT,
        max_tokens: int = 3584,
        repeat_penalty: float = 1.0,
        force_cpu: bool = False,
        timeout_sec: float = 180.0,
    ) -> tuple[str, dict[str, Any]]:
        raw_bytes = self._build_request_bytes(
            pil_img,
            prompt=prompt,
            max_tokens=max_tokens,
            repeat_penalty=repeat_penalty,
        )
        return self._post_encoded_payload(raw_bytes, force_cpu=force_cpu, timeout_sec=timeout_sec)

    def transcribe_image(
        self,
        image: Image.Image,
        *,
        is_line_crop: bool = False,
        reference_ocr_text: str = "",
        force_cpu: bool = False,
    ) -> dict[str, Any]:
        """Transcribe a page, region, or line crop with zero-hallucination verification & anti-loop retry.

        Image resizing (`2.4 MP` Lanczos) and fast-PNG encoding execute in parallel across CPU
        worker threads BEFORE acquiring a GPU slot, ensuring continuous 100% GPU feeding!
        """
        import ocr_arbitrate

        t0 = time.perf_counter()
        if force_cpu:
            with self._lifecycle_lock:
                if self._profile is not None and self._profile.get("backend") != "cpu" and not self._is_busy():
                    self._stop_locked()
                    self._ensure_started(force_cpu=True)

        max_tok = 512 if is_line_crop else 3584

        # Pass 1: Pre-scale & fast-encode on CPU before entering GPU slot semaphore!
        prep_img = plain(image) if is_line_crop else prepare(image, enlarge_pages=True)
        raw_text, prof = self._query_once(
            prep_img,
            max_tokens=max_tok,
            repeat_penalty=1.0,
            force_cpu=force_cpu,
        )
        sane, reason = ocr_arbitrate.is_vlm_sane(
            raw_text, image, reference_ocr_text=reference_ocr_text, is_line_crop=is_line_crop
        )
        pass_used = "primary_greedy"

        # Pass 2: Anti-loop / native-resolution retry with repeat_penalty=1.08
        if not sane:
            native_img = plain(image)
            retry_text, prof2 = self._query_once(
                native_img,
                max_tokens=max_tok,
                repeat_penalty=1.08,
                force_cpu=force_cpu,
            )
            if prof2:
                prof = prof2
            sane2, reason2 = ocr_arbitrate.is_vlm_sane(
                retry_text, image, reference_ocr_text=reference_ocr_text, is_line_crop=is_line_crop
            )
            if sane2:
                raw_text = retry_text
                sane = True
                reason = "ok"
                pass_used = "retry_native_rp108"
            else:
                # Pass 3 (full page only): segment page into horizontal line strips & batch across parallel GPU slots!
                if not is_line_crop and is_page(image):
                    from nuqta.layout import crop_box, segment_page

                    seg = segment_page(image, deskew=False)
                    if 1 <= len(seg.boxes) <= 34:
                        crops_to_read: list[Image.Image] = []
                        for idx, box in enumerate(seg.boxes):
                            c_im = crop_box(
                                seg,
                                box,
                                above=seg.boxes[idx - 1] if idx > 0 else None,
                                below=seg.boxes[idx + 1] if idx + 1 < len(seg.boxes) else None,
                            )
                            crops_to_read.append(c_im)

                        def _read_strip(c_im: Image.Image) -> str:
                            st, _ = self._query_once(
                                plain(c_im),
                                max_tokens=384,
                                repeat_penalty=1.06,
                                force_cpu=force_cpu,
                            )
                            st_clean = " ".join(trim_loops(clean(st)).split())
                            ok_line, _ = ocr_arbitrate.is_vlm_sane(st_clean, c_im, is_line_crop=True)
                            return st_clean if (ok_line and st_clean) else ""

                        workers = max(1, min(self.parallel_slots, len(crops_to_read)))
                        if workers > 1:
                            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vlm-strip") as pool:
                                strip_results = list(pool.map(_read_strip, crops_to_read))
                        else:
                            strip_results = [_read_strip(c) for c in crops_to_read]

                        strip_texts = [s for s in strip_results if s]
                        if strip_texts and len(strip_texts) == len(crops_to_read):
                            joined_strips = "\n".join(strip_texts)
                            sane3, reason3 = ocr_arbitrate.is_vlm_sane(
                                joined_strips, image, reference_ocr_text=reference_ocr_text, is_line_crop=False
                            )
                            if sane3:
                                raw_text = joined_strips
                                sane = True
                                reason = "ok"
                                pass_used = "retry_line_strips"
                            else:
                                reason = reason3
                        else:
                            reason = reason2
                    else:
                        reason = reason2
                else:
                    reason = reason2

        canonical_text = ocr_arbitrate.canonicalize_arabic_marks(trim_loops(raw_text) if not sane else raw_text)
        with self._active_lock:
            self._pages_served += 1
        elapsed = round(time.perf_counter() - t0, 3)

        return {
            "ok": sane,
            "text": canonical_text,
            "raw_text": raw_text,
            "sanity_reason": reason,
            "pass_used": pass_used,
            "model": prof.get("model_name", "Nuqta-Arabic-OCR-4B-Q4_K_M"),
            "backend": prof.get("backend", "vulkan_gpu"),
            "device": prof.get("device", "Vulkan0"),
            "device_name": prof.get("device_name", ""),
            "n_slots": int(prof.get("n_slots") or self._n_slots or 1),
            "seconds": elapsed,
        }

    def transcribe_many(
        self,
        tasks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Execute multiple VLM region/line transcriptions concurrently across parallel GPU slots.

        Each item in `tasks` is a dict: `{"image": PIL.Image, "is_line_crop": bool, "reference_ocr_text": str}`.
        Returns results strictly in input order.
        """
        if not tasks:
            return []
        if len(tasks) == 1:
            t = tasks[0]
            return [
                self.transcribe_image(
                    t["image"],
                    is_line_crop=bool(t.get("is_line_crop", False)),
                    reference_ocr_text=str(t.get("reference_ocr_text") or ""),
                    force_cpu=bool(t.get("force_cpu", False)),
                )
            ]

        gpu_cfg = ocr_tuning.get_config().get("gpu_acceleration") or {}
        if not gpu_cfg.get("parallel_region_vlm", True):
            return [
                self.transcribe_image(
                    t["image"],
                    is_line_crop=bool(t.get("is_line_crop", False)),
                    reference_ocr_text=str(t.get("reference_ocr_text") or ""),
                    force_cpu=bool(t.get("force_cpu", False)),
                )
                for t in tasks
            ]

        # Pre-warm server once so both workers dispatch simultaneously into active GPU slots
        self._ensure_started(force_cpu=bool(tasks[0].get("force_cpu", False)))
        workers = max(1, min(self.parallel_slots + 1, len(tasks), 3))

        def _run_one(item: dict[str, Any]) -> dict[str, Any]:
            ocr_tuning.ensure_worker_thread_performance()
            return self.transcribe_image(
                item["image"],
                is_line_crop=bool(item.get("is_line_crop", False)),
                reference_ocr_text=str(item.get("reference_ocr_text") or ""),
                force_cpu=bool(item.get("force_cpu", False)),
            )

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vlm-par") as pool:
            return list(pool.map(_run_one, tasks))


_MANAGER = NuqtaVLMManager()
atexit.register(_MANAGER.shutdown)


def get_manager() -> NuqtaVLMManager:
    return _MANAGER


def shutdown_vlm_server() -> None:
    _MANAGER.shutdown()


def vlm_hardware_status() -> dict[str, Any]:
    if ocr_tuning.cpu_only():
        return {"available": False, "reason": "cpu_only"}
    if _IMPORT_ERROR or not _LLAMA_SERVER_EXE.is_file():
        return {"available": False, "reason": _IMPORT_ERROR or "llama-server missing"}
    try:
        return _MANAGER.status_summary()
    except (OSError, MemoryError, ValueError) as exc:
        return {"available": False, "reason": str(exc)}
