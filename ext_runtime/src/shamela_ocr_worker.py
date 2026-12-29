"""Isolated 5-Tier Heritage OCR Pro Worker Process for Al-Maktaba Al-Shamela.

Runs inside `<shamela_home>\\ext_runtime\\python\\python.exe` using the upgraded
5-Tier Adaptive Arabic Heritage OCR Pro stack:
  Tier 0:   Qalam 0.1.3 Digital Arabic RTL Extraction (`qalam_bridge.py`)
  Tier 1:   Non-Destructive Heritage Preprocessing & Micro-Sharpen (`preprocess_heritage.py`)
  Tier 1.5: Zero-False-Positive Manuscript Facsimile Guard (`manuscript_detector.py`)
  Tier 2:   Lock-Free Multi-Core / DirectML Waraqa 0.1.2 ONNX Fast Path (`turath.py`)
  Tier 3:   Dual-Slot Continuous-Batching Nuqta-Arabic-OCR-4B / 0.8B VLM (`vlm_local.py`)
  Tier 4:   Visual Complexity Arbitration, Ghost-Ornament Filter & NFC Mark Guardian (`ocr_arbitrate.py`)
SQLite checkpoints commit the four layers of each new page together.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import tempfile

# Enforce strict 100% runtime isolation at startup: ONLY allow paths inside ext_runtime!
_EXT_RUNTIME_ROOT = os.path.abspath(str(Path(__file__).resolve().parent.parent)).lower()
sys.path[:] = [
    p
    for p in sys.path
    if p and os.path.abspath(p).lower().startswith(_EXT_RUNTIME_ROOT)
]
for _req_sub in ("src", "ocr_core"):
    _req_p = os.path.join(os.path.abspath(str(Path(__file__).resolve().parent.parent)), _req_sub)
    if _req_p not in sys.path:
        sys.path.insert(0, _req_p)

# Limit nested OpenMP before importing the native recognizers.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

import manuscript_detector
import ocr_arbitrate
import ocr_tuning
import pdfengine
import qalam_bridge
import turath
import vlm_local

ocr_tuning.unlock_high_performance_qos()

_FOOT_RULE_RE = re.compile(r"^\s*[_\-ـ─━═]{4,}\s*$")
_FOOT_NUM_RE = re.compile(
    r"^\s*(?:[\(\[\{«]?\s*[0-9٠-٩۰-۹]{1,3}\s*[\)\]\}\-\.،»]|[\*٭†])(?:\s|$)"
)
_EMIT_LOCK = threading.Lock()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def split_body_and_footnotes(result: dict) -> tuple[str, str]:
    """Derive Shamela (body, foot) from structured regions (Qalam, Nuqta-4B, Waraqa) or footnote rules."""
    full_text = (result.get("text") or "").strip("\n")
    if not full_text:
        return "", ""
    regions = result.get("regions") or []

    # 1. Structured region roles (`notes` vs `body`/`header`/`right`/`left`/`page`)
    note_roles = ("notes", "margin")
    if (result.get("region_offsets") != "alternative" and regions
            and any(r.get("role") in note_roles and r.get("text") for r in regions)):
        body_lines = [r["text"] for r in regions if r.get("role") not in note_roles and r.get("text")]
        foot_lines = [r["text"] for r in regions if r.get("role") in note_roles and r.get("text")]
        def normalize(parts):
            return ocr_arbitrate.canonicalize_arabic_marks("\n".join(parts).replace("\u00a0", " "))
        return normalize(body_lines).rstrip(), normalize(foot_lines).strip()

    lines = full_text.splitlines()
    if len(lines) >= 3:
        start_scan = max(1, int(len(lines) * 0.25))
        for idx in range(start_scan, len(lines) - 1):
            if _FOOT_RULE_RE.match(lines[idx]):
                tail = [ln for ln in lines[idx + 1 :] if ln.strip()]
                if tail:
                    return "\n".join(lines[:idx]).rstrip(), "\n".join(lines[idx + 1 :]).strip()

        prep_meta = result.get("preprocess") or {}
        if prep_meta.get("footnote_y") and float(prep_meta.get("footnote_conf") or 0.0) >= 0.68:
            for idx in range(max(1, int(len(lines) * 0.40)), len(lines)):
                if _FOOT_NUM_RE.match(lines[idx]):
                    return "\n".join(lines[:idx]).rstrip(), "\n".join(lines[idx:]).strip()

    return full_text, ""


def _engine_bucket(res: dict) -> str:
    tier = (res.get("engine_tier") or res.get("method") or "ocr").lower()
    if tier in ("skipped_manuscript", "blank", "error", "ocr"):
        return tier
    if tier in ("qalam", "pdf"):
        return tier
    if tier in ("nuqta_vlm", "hybrid_vlm"):
        return "vlm"
    return "waraqa"


def _hardware_display_info(mode: str = "smart_hybrid") -> dict:
    tuning = ocr_tuning.get_config()
    ms_enabled = bool((tuning.get("manuscript_filter") or {}).get("enabled", True))
    if ocr_tuning.cpu_only(mode):
        return {
            "accelerator": "CPU",
            "label_ar": "CPU متعدد الأنوية فقط (الوضع الاقتصادي السريع — Qalam + Waraqa)",
            "vlm_available": False,
            "device": "CPU",
            "device_name": "CPU",
            "vlm_model": None,
            "n_slots": 1,
            "manuscript_filter_enabled": ms_enabled,
        }
    st = vlm_local.vlm_hardware_status()
    backend = st.get("backend") or "cpu"
    dev_name = st.get("device_name") or st.get("device") or "CPU"
    n_slots = int(st.get("n_slots") or 1)
    if "vulkan" in backend:
        short_gpu = dev_name.split("(")[0].strip()
        slots_ar = f"{n_slots}× قنوات متوازية + FlashAttn" if n_slots >= 2 else "FlashAttn Turbo"
        return {
            "accelerator": "GPU_VULKAN",
            "label_ar": f"GPU Vulkan Turbo ({short_gpu} • {slots_ar}) • {st.get('model_name', 'Nuqta-4B')}",
            "vlm_available": bool(st.get("available")),
            "device": st.get("device"),
            "device_name": short_gpu,
            "vlm_model": st.get("model_name"),
            "n_slots": n_slots,
            "free_vram_mib": st.get("free_vram_mib"),
            "manuscript_filter_enabled": ms_enabled,
        }
    return {
        "accelerator": "CPU",
        "label_ar": "وضع المعالج CPU ({})".format(st.get("model_name") or "Qalam + Waraqa / Tesseract"),
        "vlm_reason": st.get("reason"),
        "vlm_available": bool(st.get("available")),
        "device": "CPU",
        "device_name": dev_name,
        "vlm_model": st.get("model_name"),
        "n_slots": 1,
        "manuscript_filter_enabled": ms_enabled,
    }


def emit(payload: dict) -> None:
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with _EMIT_LOCK:
        sys.stdout.write(line)
        sys.stdout.flush()


def _resolve_skip_manuscripts_flag(cli_val: str, job_options: dict | None = None) -> bool:
    v = (cli_val or "auto").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    if job_options and "skip_manuscripts" in job_options:
        return bool(job_options["skip_manuscripts"])
    return bool((ocr_tuning.get_config().get("manuscript_filter") or {}).get("enabled", True))


def cmd_self_check(deep_vlm: bool = False, quick: bool = False, mode: str = "smart_hybrid") -> int:
    ext_root = os.path.abspath(str(Path(__file__).resolve().parent.parent)).lower()
    leaked = [
        p
        for p in sys.path
        if p
        and (
            "shialib" in p.lower()
            or "shiacomprehensivelibrary" in p.lower()
            or (
                os.path.isabs(p)
                and not os.path.abspath(p).lower().startswith(ext_root)
                and "windows\\system32" not in os.path.abspath(p).lower()
            )
        )
    ]

    import importlib.util
    issues = {}
    qalam_file = ""
    qalam_ok = waraqa_ok = False
    waraqa_version = "quick-check" if quick else "unknown"
    try:
        spec = importlib.util.find_spec("qalam")
        qalam_file = (spec.origin or "") if spec else ""
        qalam_ok = bool(spec) and (quick or hasattr(__import__("qalam"), "Document"))
    except (ImportError, OSError, ValueError) as exc:
        issues["qalam"] = str(exc)
    try:
        if quick and not deep_vlm:
            waraqa_ok = (all((turath.MODELS / f).is_file() for f in ("v1.onnx", "lines.onnx"))
                         and importlib.util.find_spec("onnxruntime") is not None)
        else:
            reader = turath.model()
            waraqa_ok = hasattr(reader, "recognize")
            waraqa_version = getattr(reader, "version", "unknown")
    except Exception as exc:
        issues["waraqa"] = str(exc)
    tess_ok = ((pdfengine._DATA / "ara.traineddata").is_file()
               and importlib.util.find_spec("tesserocr") is not None)
    if tess_ok and not quick:
        try:
            import tesserocr
            with tesserocr.PyTessBaseAPI(path=str(pdfengine._DATA), lang="ara"):
                pass
        except Exception as exc:
            tess_ok = False
            issues["tesseract"] = str(exc)

    vlm_prof = vlm_local.vlm_hardware_status()
    vk_devices = vlm_local.detect_vulkan_devices() if vlm_prof.get("available") else []
    nuqta_4b_ok = vlm_local.MODEL_4B_GGUF.is_file() and vlm_local.MMPROJ_4B_GGUF.is_file()
    nuqta_08b_ok = vlm_local.MODEL_08B_GGUF.is_file() and vlm_local.MMPROJ_08B_GGUF.is_file()
    llama_exe_ok = vlm_local._LLAMA_SERVER_EXE.is_file()
    tuning_cfg = ocr_tuning.get_config()

    vlm_live_health = None
    if deep_vlm:
        try:
            if not vlm_prof.get("available"):
                raise RuntimeError(vlm_prof.get("reason") or "Nuqta unavailable")
            mgr = vlm_local.get_manager()
            mgr._ensure_started()
            vlm_live_health = mgr._health_ok()
        except Exception as exc:
            vlm_live_health = False
            issues["vlm"] = str(exc)
        finally:
            vlm_local.shutdown_vlm_server()

    sig = "quick" if (quick and not deep_vlm) else turath.signature(mode, "ara")
    hw = _hardware_display_info(mode)
    all_ok = not leaked and (waraqa_ok or tess_ok) and vlm_live_health is not False

    emit({
        "event": "self_check",
        "ok": all_ok,
        "quick": bool(quick and not deep_vlm),
        "python": sys.executable,
        "ext_runtime_root": ext_root,
        "pdfengine_file": os.path.abspath(pdfengine.__file__),
        "turath_file": os.path.abspath(turath.__file__),
        "qalam_file": qalam_file,
        "vlm_local_file": os.path.abspath(vlm_local.__file__),
        "manuscript_detector_file": os.path.abspath(manuscript_detector.__file__),
        "tuning_json_file": str(ocr_tuning.TUNING_JSON_PATH),
        "leaked_paths": leaked,
        "engines": {
            "qalam_ready": qalam_ok,
            "tesseract_ready": tess_ok,
            "errors": issues,
            "waraqa_ready": waraqa_ok,
            "waraqa_version": waraqa_version,
            "llama_server_ready": llama_exe_ok,
            "nuqta_4b_gguf_ready": nuqta_4b_ok,
            "nuqta_08b_gguf_ready": nuqta_08b_ok,
            "manuscript_guard_ready": True,
            "vlm_live_health": vlm_live_health,
        },
        "vulkan_devices": vk_devices,
        "selected_vlm_profile": {
            "backend": vlm_prof.get("backend"),
            "device": vlm_prof.get("device"),
            "device_name": vlm_prof.get("device_name"),
            "model_name": vlm_prof.get("model_name"),
            "ngl": vlm_prof.get("ngl"),
            "n_slots": vlm_prof.get("n_slots", 1),
            "flash_attn": vlm_prof.get("flash_attn", "on"),
            "free_vram_mib": vlm_prof.get("free_vram_mib"),
            "free_ram_mib": vlm_prof.get("free_ram_mib"),
        },
        "tuning": tuning_cfg,
        "hardware": hw,
        "signature": sig,
    })
    return 0 if all_ok else 2


def cmd_extract_pages(
    pdf_path: Path,
    pages_spec: str,
    mode: str,
    out_json: Path | None,
    skip_manuscripts_cli: str = "auto",
) -> int:
    stream = None
    try:
        skip_ms = _resolve_skip_manuscripts_flag(skip_manuscripts_cli)
        total = pdfengine.count(pdf_path)
        if pages_spec == "all":
            numbers = range(1, total + 1)
        else:
            numbers = []
            for part in pages_spec.split(","):
                part = part.strip()
                if "-" in part:
                    a, b = part.split("-", 1)
                    numbers.extend(range(max(1, int(a)), min(total, int(b)) + 1))
                elif part:
                    numbers.append(int(part))
            numbers = list(dict.fromkeys(n for n in numbers if 1 <= n <= total))
        if out_json:
            if out_json.resolve() == pdf_path.resolve():
                raise ValueError("ملف المخرجات يطابق المصدر")
            out_json.parent.mkdir(parents=True, exist_ok=True)
            stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                                 dir=out_json.parent, prefix=".shamela-")
            stream.write('{"pages":{')
        counts = {"qalam": 0, "waraqa": 0, "vlm": 0, "skipped_manuscript": 0}
        hw = _hardware_display_info(mode)

        extracted_count = 0
        for n, res in pdfengine.extract_batch(pdf_path, numbers, mode=mode, lang="ara", skip_manuscripts=skip_ms):
            clean_txt = ocr_arbitrate.canonicalize_arabic_marks((res.get("text") or "").replace("\u00a0", " "))
            res["text"] = clean_txt
            body, foot = split_body_and_footnotes(res)
            bucket = _engine_bucket(res)
            counts[bucket] = counts.get(bucket, 0) + 1

            extracted_count += 1
            if stream:
                if extracted_count > 1:
                    stream.write(",")
                stream.write(json.dumps(str(n)) + ":")
                json.dump({
                    "page": n,
                    "text": clean_txt,
                    "body": body,
                    "foot": foot,
                    "method": res.get("method", "ocr"),
                    "engine_tier": res.get("engine_tier", res.get("method", "ocr")),
                    "model": res.get("model"),
                    "provider": res.get("provider"),
                    "confidence": res.get("confidence"),
                    "manuscript_filter": res.get("manuscript_filter"),
                    "ghost_ornaments_filtered": res.get("ghost_ornaments_filtered", 0),
                    "vlm_rescued_lines": res.get("vlm_rescued_lines", 0),
                    "flags": res.get("flags", []),
                    "review_queue": res.get("review_queue", []),
                    "arbitration": res.get("arbitration"),
                    "seconds": res.get("seconds"),
                }, stream, ensure_ascii=False)
            emit({
                "event": "page_done",
                "page": n,
                "total": len(numbers),
                "method": res.get("method"),
                "engine_tier": res.get("engine_tier"),
                "confidence": res.get("confidence"),
                "engine_counts": dict(counts),
                "skipped_manuscript_pages": counts["skipped_manuscript"],
                "hardware": hw["accelerator"],
            })

        if stream:
            summary = {"pdf": str(pdf_path), "mode": mode, "skip_manuscripts": skip_ms, "hardware": hw,
                       "engine_counts": counts, "total_pages": total}
            stream.write("}," + json.dumps(summary, ensure_ascii=False)[1:])
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(stream.name, out_json)
            stream = None
        if counts.get("error"):
            emit({"event": "error", "message": "تعذرت قراءة بعض الصفحات", "engine_counts": counts})
            return 2
        emit({
            "event": "completed",
            "extracted_count": extracted_count,
            "total_pages": total,
            "engine_counts": counts,
            "skipped_manuscript_pages": counts["skipped_manuscript"],
            "hardware": hw,
        })
        return 0
    finally:
        if stream:
            stream.close()
            Path(stream.name).unlink(missing_ok=True)
        vlm_local.shutdown_vlm_server()
        qalam_bridge.clear_cache()
        manuscript_detector.clear_document_context(pdf_path)
        gc.collect()


def _run_single_job_core(
    db_path: Path,
    job_id: int,
    max_pages: int = 0,
    stop_file: Path | None = None,
    skip_manuscripts_cli: str = "auto",
    shutdown_vlm_on_exit: bool = True,
) -> tuple[int, str]:
    """Run or resume a single persistent OCR conversion/import job.

    Returns `(exit_code, outcome)` where `outcome` is `'completed'`, `'paused'`, or `'error'`.
    When `shutdown_vlm_on_exit=False` (used by `run-batch-jobs`), the warm Nuqta VLM GPU server
    stays loaded in VRAM across books for zero cold-start delay between books!
    """
    import heritage_spell
    import layers_store

    pdf_path: Path | None = None
    try:
        store = layers_store.LayersStore(db_path)
        job = store.get_job(job_id)
        if not job:
            emit({"event": "error", "job_id": job_id, "message": f"مهمة التحويل رقم {job_id} غير موجودة"})
            return 1, "error"

        book_uid = job["book_uid"]
        src_info = store.get_layer1_source(book_uid)
        if not src_info or not src_info.get("vault_pdf_path"):
            emit({"event": "error", "job_id": job_id, "book_uid": book_uid, "message": "ملف PDF الأصلي غير مسجل في الطبقة الأولى"})
            return 1, "error"

        pdf_path = Path(src_info["vault_pdf_path"])
        if not pdf_path.is_file():
            emit({"event": "error", "job_id": job_id, "book_uid": book_uid, "message": f"ملف PDF غير موجود: {pdf_path}"})
            return 1, "error"

        actual_sha = sha256_file(pdf_path)
        if actual_sha != src_info["pdf_sha256"]:
            store.update_job_status(job_id, "failed", error="عدم تطابق بصمة SHA-256 لملف PDF الأصلي")
            emit({"event": "error", "job_id": job_id, "book_uid": book_uid, "message": "فشل التحقق من سلامة بصمة ملف PDF الأصلي (الطبقة 1)"})
            return 1, "error"

        job_opts: dict = {}
        raw_opts = job.get("job_options_json")
        if raw_opts:
            try:
                parsed = json.loads(raw_opts)
                if isinstance(parsed, dict):
                    job_opts = parsed
            except ValueError as exc:
                raise ValueError("خيارات مهمة التحويل تالفة") from exc

        skip_ms = _resolve_skip_manuscripts_flag(skip_manuscripts_cli, job_opts)
        mode = job.get("ocr_mode") or "smart_hybrid"
        if ocr_tuning.cpu_only(mode):
            vlm_local.shutdown_vlm_server()
            mode = "cpu_fast" if mode != "fast" else mode
        hw = _hardware_display_info(mode)
        tuning_cfg = ocr_tuning.get_config()
        use_async_writer = bool((tuning_cfg.get("gpu_acceleration") or {}).get("async_db_writer", True))
        omit_ms_txt = bool((tuning_cfg.get("manuscript_filter") or {}).get("omit_from_exported_txt", True))

        total_pages = pdfengine.count(pdf_path)
        store.set_source_page_count(book_uid, total_pages)
        completed_set = store.get_completed_raw_pages(book_uid)
        pending = [p for p in range(1, total_pages + 1) if p not in completed_set]

        # Pre-seed manuscript appendix context if resuming right after an already-completed divider page!
        if completed_set and pending and skip_ms:
            first_pending = min(pending)
            window = max(2, int(tuning_cfg.get("manuscript_filter", {}).get("appendix_context_window_pages", 8)))
            for prev_p in range(max(1, first_pending - window), first_pending):
                if prev_p in completed_set:
                    prev_row = store.get_raw_page(book_uid, prev_p)
                    if prev_row and prev_row.get("method") != "skipped_manuscript":
                        manuscript_detector.record_if_section_divider(
                            pdf_path, prev_p, prev_row.get("raw_full_text") or ""
                        )

        resumed_from = min(pending) if pending else total_pages + 1
        store.update_job_status(job_id, "running", total_pages=total_pages, done_pages=len(completed_set))
        emit({
            "event": "started",
            "job_id": job_id,
            "book_uid": book_uid,
            "ocr_mode": mode,
            "skip_manuscripts": skip_ms,
            "hardware": hw,
            "pdf_sha256": actual_sha,
            "total_pages": total_pages,
            "already_completed": len(completed_set),
            "resumed_from_page": resumed_from if len(completed_set) > 0 and pending else 1,
        })

        if max_pages > 0:
            pending = pending[:max_pages]

        processed_now = 0
        counts = {"qalam": 0, "waraqa": 0, "vlm": 0, "skipped_manuscript": 0}
        if completed_set:
            for method, number in store.get_method_counts(book_uid).items():
                bucket = _engine_bucket({"method": method})
                counts[bucket] = counts.get(bucket, 0) + number
        stop_evt = threading.Event()
        writer_errors: list[BaseException] = []

        if stop_file and stop_file.exists():
            pending = []

        def _persist_one_page(page_no: int, res: dict, writer=None) -> None:
            nonlocal processed_now
            clean_full = ocr_arbitrate.canonicalize_arabic_marks((res.get("text") or "").replace("\u00a0", " "))
            res["text"] = clean_full
            is_skipped_ms = (res.get("method") == "skipped_manuscript")
            raw_body, raw_foot = ("", "") if is_skipped_ms and not clean_full else split_body_and_footnotes(res)
            bucket = _engine_bucket(res)
            counts[bucket] = counts.get(bucket, 0) + 1

            meta = {
                "method": res.get("method"),
                "engine_tier": res.get("engine_tier", res.get("method")),
                "model": res.get("model"),
                "provider": res.get("provider"),
                "confidence": res.get("confidence"),
                "dpi": res.get("dpi"),
                "page_type": res.get("page_type"),
                "manuscript_filter": res.get("manuscript_filter"),
                "ghost_ornaments_filtered": res.get("ghost_ornaments_filtered", 0),
                "vlm_rescued_lines": res.get("vlm_rescued_lines", 0),
                "flags": res.get("flags") or [],
                "review_queue": res.get("review_queue") or [],
                "arbitration": res.get("arbitration"),
                "seconds": res.get("seconds"),
            }
            proposals = (
                []
                if is_skipped_ms or (not raw_body and not raw_foot)
                else heritage_spell.analyze_page(
                    raw_body=raw_body,
                    raw_foot=raw_foot,
                    page_no=page_no,
                    ocr_meta=meta,
                )
            )
            store.save_layer2_page_checkpoint(
                writer=writer,
                proposals=proposals,
                job_id=job_id,
                book_uid=book_uid,
                page_no=page_no,
                pdf_page_no=page_no,
                printed_label=str(res.get("pdf_label") or page_no),
                raw_full_text=clean_full,
                raw_body=raw_body,
                raw_foot=raw_foot,
                method=res.get("method") or "ocr",
                confidence=res.get("confidence"),
                ocr_meta=meta,
            )

            if bucket == "vlm":
                hw.update(_hardware_display_info(mode))
            processed_now += 1
            done_count = len(completed_set) + processed_now
            emit({
                "event": "page_done",
                "job_id": job_id,
                "book_uid": book_uid,
                "page": page_no,
                "done_pages": done_count,
                "total_pages": total_pages,
                "method": res.get("method"),
                "engine_tier": res.get("engine_tier", res.get("method")),
                "confidence": res.get("confidence"),
                "proposals": len(proposals),
                "engine_counts": dict(counts),
                "advanced_vlm_pages": counts["vlm"],
                "qalam_pages": counts["qalam"],
                "waraqa_pages": counts["waraqa"],
                "skipped_manuscript_pages": counts["skipped_manuscript"],
                "hardware_label": hw["label_ar"],
                "on_battery": ocr_tuning.on_battery(),
                "seconds": res.get("seconds"),
                "provider": res.get("provider"),
            })

        write_q: "queue.Queue[tuple[int, dict] | None]" = queue.Queue(maxsize=min(8, 2 * pdfengine.worker_limit(mode)))
        writer_thread: threading.Thread | None = None

        if use_async_writer and pending:
            def _db_writer_loop() -> None:
                # Always drain the queue on failure so a producer cannot deadlock on put().
                try:
                    with store.checkpoint_writer() as writer:
                        while True:
                            item = write_q.get()
                            if item is None:
                                return
                            _persist_one_page(*item, writer=writer)
                except BaseException as exc:
                    writer_errors.append(exc)
                    stop_evt.set()
                    while write_q.get() is not None:
                        continue

            writer_thread = threading.Thread(target=_db_writer_loop, name="ocr-db-writer", daemon=True)
            writer_thread.start()

        page_err_code = 0
        try:
            if pending:
                for page_no, res in pdfengine.extract_batch(
                    pdf_path,
                    pending,
                    mode=mode,
                    lang="ara",
                    stop=stop_evt,
                    skip_manuscripts=skip_ms,
                ):
                    if writer_errors:
                        raise writer_errors[0]
                    if res.get("method") == "error":
                        stop_evt.set()
                        if writer_thread is not None:
                            write_q.put(None)
                            writer_thread.join()
                            writer_thread = None
                        err_msg = "; ".join(res.get("flags") or ["خطأ أثناء استخراج الصفحة"])
                        store.update_job_status(job_id, "interrupted", error=f"صفحة {page_no}: {err_msg}")
                        emit({"event": "error", "job_id": job_id, "book_uid": book_uid, "page": page_no, "message": err_msg})
                        page_err_code = 2
                        break

                    if writer_thread is not None:
                        # Never retain full page images or unneeded word/alternative arrays in the queue.
                        for key in ("words", "alternatives", "review", "geometry"):
                            res.pop(key, None)
                        write_q.put((page_no, res))
                    else:
                        _persist_one_page(page_no, res)

                    if stop_file and stop_file.exists():
                        stop_evt.set()
                        break
        finally:
            if writer_thread is not None:
                write_q.put(None)
                writer_thread.join()

        if writer_errors:
            raise writer_errors[0]
        if page_err_code != 0:
            return page_err_code, "error"

        saved = store.get_completed_raw_pages(book_uid)
        if total_pages <= 0 or any(p < 1 or p > total_pages for p in saved):
            raise ValueError("أرقام الصفحات المحفوظة غير متوافقة مع ملف PDF")
        final_done = len(saved)
        if final_done < total_pages:
            store.update_job_status(
                job_id,
                "paused",
                total_pages=total_pages,
                done_pages=final_done,
                error="توقف مؤقت عند نقطة استئناف آمنة",
            )
            emit({
                "event": "paused",
                "job_id": job_id,
                "book_uid": book_uid,
                "done_pages": final_done,
                "total_pages": total_pages,
                "next_resume_page": next(p for p in range(1, total_pages + 1) if p not in saved),
                "engine_counts": counts,
                "advanced_vlm_pages": counts["vlm"],
                "skipped_manuscript_pages": counts["skipped_manuscript"],
            })
            return 0, "paused"

        store.rebuild_layer4_book(book_uid, missing_only=True)
        out_txt = job.get("out_txt_path")
        if out_txt:
            out_p = Path(out_txt)
            if out_p.suffix.lower() != ".txt" or out_p.resolve() in (pdf_path.resolve(), db_path.resolve()):
                raise ValueError("حدد ملف TXT مستقلاً لحفظ النتيجة")
            out_p.parent.mkdir(parents=True, exist_ok=True)
            store.export_layer4_txt(book_uid, out_p, omit_skipped_manuscripts=omit_ms_txt)

        stats = store.get_book_layer_summary(book_uid)
        store.update_job_status(job_id, "completed", total_pages=total_pages, done_pages=total_pages, error=None)
        emit({
            "event": "completed",
            "job_id": job_id,
            "book_uid": book_uid,
            "ocr_mode": mode,
            "skip_manuscripts": skip_ms,
            "hardware": hw,
            "engine_counts": counts,
            "advanced_vlm_pages": counts["vlm"],
            "skipped_manuscript_pages": int(stats.get("skipped_manuscript_pages", counts["skipped_manuscript"])),
            "total_pages": total_pages,
            "out_txt": out_txt,
            "layer_summary": stats,
        })
        return 0, "completed"
    except Exception as exc:
        try:
            store = layers_store.LayersStore(db_path)
            store.update_job_status(job_id, "failed", error=str(exc)[:300])
        except Exception as db_exc:
            emit({"event": "error", "job_id": job_id, "message": f"{exc} ({db_exc})"})
            return 1, "error"
        emit({"event": "error", "job_id": job_id, "message": str(exc)})
        return 1, "error"
    finally:
        if shutdown_vlm_on_exit:
            vlm_local.shutdown_vlm_server()
            qalam_bridge.clear_cache()
            manuscript_detector.clear_document_context()
        else:
            if pdf_path is not None:
                qalam_bridge.evict_document(pdf_path)
                manuscript_detector.clear_document_context(pdf_path)
            else:
                qalam_bridge.clear_cache()
                manuscript_detector.clear_document_context()
        gc.collect()


def cmd_job_run(
    db_path: Path,
    job_id: int,
    max_pages: int = 0,
    stop_file: Path | None = None,
    skip_manuscripts_cli: str = "auto",
) -> int:
    """Run or resume a single persistent OCR conversion/import job."""
    rc, _ = _run_single_job_core(
        db_path,
        job_id,
        max_pages=max_pages,
        stop_file=stop_file,
        skip_manuscripts_cli=skip_manuscripts_cli,
        shutdown_vlm_on_exit=True,
    )
    return rc


def cmd_batch_jobs_run(
    db_path: Path,
    job_ids_csv: str,
    stop_file: Path | None = None,
    skip_manuscripts_cli: str = "auto",
) -> int:
    """Execute a queue of OCR jobs inside a single warm worker process (zero GPU reload between books!)."""
    job_ids: list[int] = []
    for tok in (job_ids_csv or "").split(","):
        tok = tok.strip()
        if tok.isdigit() and int(tok) > 0:
            job_ids.append(int(tok))

    if not job_ids:
        emit({"event": "error", "message": "لا توجد مهام تحويل صالحة للتشغيل الدفعي"})
        return 1

    completed_jobs: list[int] = []
    failed_jobs: list[int] = []
    paused_at_job: int | None = None

    try:
        emit({
            "event": "batch_started",
            "total_jobs": len(job_ids),
            "job_ids": job_ids,
        })
        for idx, jid in enumerate(job_ids, 1):
            if stop_file and stop_file.exists():
                paused_at_job = jid
                emit({
                    "event": "batch_paused",
                    "job_id": jid,
                    "job_index": idx,
                    "total_jobs": len(job_ids),
                    "completed_jobs": list(completed_jobs),
                    "failed_jobs": list(failed_jobs),
                })
                return 0

            emit({
                "event": "batch_job_starting",
                "job_id": jid,
                "job_index": idx,
                "total_jobs": len(job_ids),
            })
            rc, outcome = _run_single_job_core(
                db_path,
                jid,
                max_pages=0,
                stop_file=stop_file,
                skip_manuscripts_cli=skip_manuscripts_cli,
                shutdown_vlm_on_exit=False,
            )
            if outcome == "paused":
                paused_at_job = jid
                emit({
                    "event": "batch_paused",
                    "job_id": jid,
                    "job_index": idx,
                    "total_jobs": len(job_ids),
                    "completed_jobs": list(completed_jobs),
                    "failed_jobs": list(failed_jobs),
                })
                return 0
            if rc == 0 and outcome == "completed":
                completed_jobs.append(jid)
            else:
                failed_jobs.append(jid)

        emit({
            "event": "batch_completed",
            "total_jobs": len(job_ids),
            "completed_count": len(completed_jobs),
            "failed_count": len(failed_jobs),
            "completed_jobs": completed_jobs,
            "failed_jobs": failed_jobs,
            "paused_at_job": paused_at_job,
        })
        return 0
    finally:
        vlm_local.shutdown_vlm_server()
        qalam_bridge.clear_cache()
        manuscript_detector.clear_document_context()
        gc.collect()


def main() -> int:
    parser = argparse.ArgumentParser(description="Shamela Isolated 5-Tier Heritage OCR Pro Worker")
    parser.add_argument("--command", required=True, choices=["self-check", "extract-pages", "run-job", "run-batch-jobs"])
    parser.add_argument("--pdf", type=str, default="")
    parser.add_argument("--pages", type=str, default="all")
    parser.add_argument("--mode", type=str, default="smart_hybrid")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--db", type=str, default="")
    parser.add_argument("--job-id", type=int, default=0)
    parser.add_argument("--job-ids", type=str, default="")
    parser.add_argument("--max-pages", type=int, default=0)
    parser.add_argument("--stop-file", type=str, default="")
    parser.add_argument("--skip-manuscripts", type=str, default="auto")
    parser.add_argument("--deep-vlm", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.command == "self-check":
        ocr_tuning.active_mode.set(args.mode)
        return cmd_self_check(deep_vlm=args.deep_vlm, quick=args.quick, mode=args.mode)
    if args.command == "extract-pages":
        return cmd_extract_pages(
            Path(args.pdf),
            args.pages,
            args.mode,
            Path(args.out_json) if args.out_json else None,
            skip_manuscripts_cli=args.skip_manuscripts,
        )
    if args.command == "run-job":
        return cmd_job_run(
            Path(args.db),
            args.job_id,
            max_pages=args.max_pages,
            stop_file=Path(args.stop_file) if args.stop_file else None,
            skip_manuscripts_cli=args.skip_manuscripts,
        )
    if args.command == "run-batch-jobs":
        return cmd_batch_jobs_run(
            Path(args.db),
            args.job_ids,
            stop_file=Path(args.stop_file) if args.stop_file else None,
            skip_manuscripts_cli=args.skip_manuscripts,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
