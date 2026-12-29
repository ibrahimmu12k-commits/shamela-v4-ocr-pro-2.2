"""Arabic page routing, multiscale Waraqa, selective Nuqta and manuscript screening."""
from __future__ import annotations

from pathlib import Path
import copy
import hashlib
import os
import statistics
import threading
import unicodedata

import cv2
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein as Lev

import evidence
import hybrid
import manuscript_detector
import ocr_arbitrate
import ocr_tuning
import preprocess_heritage

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models" / "turath"
_init_lock = threading.Lock()
_reader = None
_reader_key = None
_detector_lock = threading.Lock()
_recognition_lock = threading.Lock()


def detect_lines(reader, image):
    # DirectML does not allow simultaneous Run calls on the same session.
    if "DmlExecutionProvider" in reader.finder.session.get_providers():
        with _detector_lock:
            return list(reader.finder.detect(image))
    return reader.finder.detect(image)


def signature(mode, lang):
    from importlib.metadata import PackageNotFoundError, version

    h = hashlib.sha256()
    core_files = (
        "pdfengine.py",
        "turath.py",
        "hybrid.py",
        "paddle_local.py",
        "evidence.py",
        "qalam_bridge.py",
        "preprocess_heritage.py",
        "vlm_local.py",
        "ocr_arbitrate.py",
        "ocr_tuning.py",
        "manuscript_detector.py",
    )
    paths = [BASE / n for n in core_files if (BASE / n).is_file()]
    for name in ("models", "tessdata", "waraqa", "pyclipper"):
        if (BASE / name).is_dir():
            paths.extend(
                p
                for p in sorted((BASE / name).rglob("*"))
                if p.is_file() and p.suffix in {".py", ".onnx", ".json", ".yml", ".pyd", ".traineddata"}
            )
    for p in paths:
        h.update(p.relative_to(BASE).as_posix().encode())
        with p.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())

    versions = {}
    for name in (
        "qalam",
        "nuqta-ocr",
        "numpy",
        "pillow",
        "opencv-python",
        "opencv-python-headless",
        "PyMuPDF",
        "pypdfium2",
        "tesserocr",
        "onnxruntime",
        "onnxruntime-directml",
        "rapidfuzz",
    ):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass

    vlm_info = {}
    try:
        import vlm_local
        vlm_info = vlm_local.vlm_hardware_status()
    except Exception as exc:
        vlm_info = {"available": False, "error": str(exc)}

    return dict(
        build="1.4.0",
        code_models=h.hexdigest(),
        mode=mode,
        lang=lang,
        dependencies=versions,
        vlm_hardware=vlm_info,
        tuning=ocr_tuning.get_config(),
        waraqa_env={k: v for k, v in sorted(os.environ.items()) if k.startswith("WARAQA_")},
        legacy=os.getenv("RUBAIE_LEGACY_OCR") == "1",
    )


def model():
    """Return thread-safe singleton Waraqa instance using thread-local `dims` tracking."""
    global _reader, _reader_key
    mode = ocr_tuning.active_mode.get()
    key = (ocr_tuning.cpu_only(), mode == "vlm_max", os.getenv("SHAMELA_DISABLE_DML"))
    with _init_lock:
        if _reader is None or _reader_key != key:
            from waraqa import Waraqa

            cfg = ocr_tuning.get_config()["gpu_acceleration"]
            workers = ocr_tuning.compute_optimal_prefetch_workers(mode, ocr_tuning.available_memory_mib())
            onnx_threads = max(1, min(int(cfg["onnx_cpu_threads"]), ocr_tuning.available_cpus() // workers))

            class ThreadSafeMetered(Waraqa):
                def __init__(self, *args, **kwargs):
                    self._tls = threading.local()
                    super().__init__(*args, **kwargs)

                @property
                def dims(self) -> list:
                    d = getattr(self._tls, "dims", None)
                    if d is None:
                        d = []
                        self._tls.dims = d
                    return d

                @dims.setter
                def dims(self, value: list) -> None:
                    self._tls.dims = list(value)

                def _recognize_lines(self, inputs):
                    self.dims.extend([list(a.shape[::-1]) for a in inputs])
                    if "DmlExecutionProvider" in self.session.get_providers():
                        with _recognition_lock:
                            return super()._recognize_lines(inputs)
                    return super()._recognize_lines(inputs)

            _reader = ThreadSafeMetered(MODELS / "v1.onnx", onnx_threads, MODELS / "lines.onnx")
            _reader_key = key
        return _reader


def read(reader, images, limit=24):
    if ocr_tuning.cpu_only():
        # Long lines have wide intermediate ONNX tensors. Limit peak memory per page.
        limit = min(limit, 4 if ocr_tuning.available_memory_mib() < 2000 else 10)
    ret = []
    for j in range(0, len(images), limit):
        group = images[j : j + limit]
        reader.dims = []
        try:
            lines = reader.recognize(group, split=False)
            cur_dims = list(reader.dims)
            if len(lines) != len(group) or len(lines) != len(cur_dims):
                raise ValueError("line count")
            ret.extend(zip(lines, cur_dims))
        except Exception as exc:
            if (
                not (
                    isinstance(exc, MemoryError)
                    or any(s in str(exc).lower() for s in ("allocat", "out of memory", "bad_alloc"))
                )
                or limit <= 2
            ):
                raise
            ret.extend(read(reader, group, limit // 2))
    return ret


def regions(a, reader, layout, prep_footnote_y=None):
    h, w = a.shape
    ink = (a < 145).astype("uint8")

    def rules(kernel):
        mask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
        return cv2.connectedComponentsWithStats(mask)[2][1:].tolist()

    bars = rules((1, max(8, w // 8)))
    grid = len(bars) >= 3 and len(rules((max(8, h // 10), 1))) >= 2
    candidates = [
        (x, y + z // 2, r)
        for x, y, r, z, _ in bars
        if 0.28 * h < y < 0.94 * h and x > 0.30 * w and x + r > 0.72 * w and z < h * 0.010 and r < 0.68 * w
    ]

    def detect(l, t, r, b):
        boxes = []
        for x, y, u, v in detect_lines(reader, a[t:b, l:r]):
            box = [max(l, l + int(x)), max(t, t + int(y)), min(r, l + int(u)), min(b, t + int(v))]
            if box[2] - box[0] >= 3 and box[3] - box[1] >= 3:
                boxes.append(box)
        return boxes

    def rows(boxes):
        groups = []
        for box in sorted(boxes, key=lambda b: (b[1] + b[3], -b[2])):
            if groups:
                prev = groups[-1][0]
                if min(prev[3], box[3]) - max(prev[1], box[1]) > 0.52 * min(prev[3] - prev[1], box[3] - box[1]):
                    groups[-1].append(box)
                    continue
            groups.append([box])
        return [b for group in groups for b in sorted(group, key=lambda b: -b[2])]

    boxes = detect(0, 0, w, h)
    meta = dict(grid=grid, separator_candidates=candidates, initial_boxes=len(boxes), route="page")
    if not boxes:
        return [], meta

    mid = w // 2
    right = [b for b in boxes if b[0] >= mid]
    left = [b for b in boxes if b[2] <= mid]
    span = [b for b in boxes if b not in left + right]
    if (
        not grid
        and min(len(right), len(left)) >= 4
        and not any(0.13 * h < b[1] < 0.86 * h for b in span)
        and (layout["central_gutter"] or layout["wide"])
    ):
        meta["route"] = "spread" if layout["wide"] else "columns"
        out = []
        for role, group in [
            ("header", [b for b in span if b[1] < 0.13 * h]),
            ("right", right),
            ("left", left),
            ("footer", [b for b in span if b[1] >= 0.13 * h]),
        ]:
            out.extend((role, b) for b in rows(group))
        return out, meta

    if grid:
        meta["route"] = "table-review"

    chosen_sep = None
    if len(candidates) == 1 and not grid:
        x, y, length = candidates[0]
        if length >= w / 4:
            bars_long = rules((1, max(8, w // 4)))
            nearby = [
                (u, v + z // 2, r)
                for u, v, r, z, _ in bars_long
                if abs(v + z // 2 - y) < 0.004 * h and u > 0.30 * w and u + r > 0.72 * w
            ]
            if len(nearby) == 1:
                x, y, length = nearby[0]
        chosen_sep = (x, y, length)
    elif not grid and prep_footnote_y is not None:
        chosen_sep = (int(w * 0.5), int(prep_footnote_y), int(w * 0.35))

    if chosen_sep is not None and not grid:
        x, y, length = chosen_sep
        main = [b for b in boxes if (b[1] + b[3]) / 2 < y]
        notes = [b for b in boxes if b not in main]
        if len(main) >= 2 and notes:
            median = lambda bs: statistics.median(b[3] - b[1] for b in bs)
            ratio = median(notes) / max(1.0, median(main))
            gap = min(b[1] for b in notes) - max(b[3] for b in main)
            crosses = any(b[1] + 0.2 * (b[3] - b[1]) < y < b[3] - 0.2 * (b[3] - b[1]) for b in boxes)
            meta.update(separator=y, height_ratio=round(ratio, 3), gap=gap, crosses=crosses)
            if not crosses and (ratio < 0.98 or gap > 0.38 * median(main) or prep_footnote_y is not None):
                meta["route"] = "page-with-notes"
                if length >= w / 4 and ratio < 0.96:
                    def safe(old, new):
                        return len(new) == len(old) and all(
                            min(a2[2], b2[2]) - max(a2[0], b2[0]) > 0.82 * max(a2[2] - a2[0], b2[2] - b2[0])
                            and abs(a2[1] + a2[3] - b2[1] - b2[3]) < 0.65 * (a2[3] - a2[1])
                            for a2, b2 in zip(rows(old), rows(new))
                        )

                    for role, old, new in [("body", main, detect(0, 0, w, y)), ("notes", notes, detect(0, y, w, h))]:
                        if safe(old, new):
                            old[:] = new
                            meta[role + "_redetected"] = True
                        else:
                            meta[role + "_redetected"] = False
                return [("body", b) for b in rows(main)] + [("notes", b) for b in rows(notes)], meta

    return [("table" if grid else "page", b) for b in rows(boxes)], meta


def _run_vlm_full_page(
    prep: preprocess_heritage.HeritagePreprocessResult,
    sep_y: int | None = None,
    reference_ocr_text: str = "",
) -> dict | None:
    """Run Nuqta-4B VLM on full page, dispatching split regions (`body`+`notes` or `right`+`left`) in parallel across GPU slots!"""
    import vlm_local

    mgr = vlm_local.get_manager()
    rgb = prep.pil_rgb
    w, h = rgb.size
    effective_sep = sep_y if sep_y is not None else (prep.footnote_y if prep.footnote_rule_confidence >= 0.65 else None)

    def whole_page():
        res_full = mgr.transcribe_image(rgb, is_line_crop=False, reference_ocr_text=reference_ocr_text)
        if not res_full["ok"]:
            return None
        text = res_full["text"].strip()
        return dict(res_full, text=text, vlm_seconds=res_full["seconds"],
                    regions=[{"role": "body", "text": text, "confidence": 98.5,
                              "decision": "nuqta-vlm-page"}] if text else [])

    # Case A: Geometric Footnote Split (dispatch body + notes simultaneously across parallel GPU slots!)
    if effective_sep is not None and int(h * 0.24) < effective_sep < int(h * 0.94):
        body_crop = rgb.crop((0, 0, w, max(16, effective_sep - 2)))
        foot_crop = rgb.crop((0, min(h - 8, effective_sep + 2), w, h))
        res_body, res_foot = mgr.transcribe_many([
            {"image": body_crop, "is_line_crop": False},
            {"image": foot_crop, "is_line_crop": False},
        ])
        if not res_body["ok"] or not res_foot["ok"] or not res_body["text"].strip():
            return whole_page()
        b_txt = (res_body["text"] or "").strip()
        f_txt = (res_foot["text"] or "").strip() if res_foot["ok"] else ""
        regs = []
        if b_txt:
            regs.append({"role": "body", "text": b_txt, "confidence": 98.5, "decision": "nuqta-vlm-body"})
        if f_txt:
            regs.append({"role": "notes", "text": f_txt, "confidence": 98.5, "decision": "nuqta-vlm-notes"})
        combined = b_txt + ("\n" + f_txt if f_txt else "")
        return {
            "text": combined,
            "regions": regs,
            "model": res_body["model"],
            "backend": res_body["backend"],
            "device": res_body["device"],
            "device_name": res_body["device_name"],
            "pass_used": res_body["pass_used"],
            "vlm_seconds": round(max(res_body["seconds"], res_foot["seconds"]), 3),
        }

    # Case B: Two-Column RTL Split (dispatch Right & Left columns concurrently across parallel GPU slots!)
    if prep.two_columns and prep.gutter_x and int(w * 0.35) < prep.gutter_x < int(w * 0.65):
        gx = int(prep.gutter_x)
        right_crop = rgb.crop((gx, 0, w, h))
        left_crop = rgb.crop((0, 0, gx, h))
        res_r, res_l = mgr.transcribe_many([
            {"image": right_crop, "is_line_crop": False},
            {"image": left_crop, "is_line_crop": False},
        ])
        if not res_r["ok"] or not res_l["ok"]:
            return whole_page()
        r_txt = (res_r["text"] or "").strip() if res_r["ok"] else ""
        l_txt = (res_l["text"] or "").strip() if res_l["ok"] else ""
        regs = []
        if r_txt:
            regs.append({"role": "right", "text": r_txt, "confidence": 98.2, "decision": "nuqta-vlm-right-col"})
        if l_txt:
            regs.append({"role": "left", "text": l_txt, "confidence": 98.2, "decision": "nuqta-vlm-left-col"})
        combined = "\n".join(p for p in (r_txt, l_txt) if p)
        return {
            "text": combined,
            "regions": regs,
            "model": res_r["model"],
            "backend": res_r["backend"],
            "device": res_r["device"],
            "device_name": res_r["device_name"],
            "pass_used": res_r["pass_used"],
            "vlm_seconds": round(max(res_r["seconds"], res_l["seconds"]), 3),
        }

    return whole_page()


def _rescue_lines_with_vlm(
    prep: preprocess_heritage.HeritagePreprocessResult,
    lines: list[dict],
    indices: list[int],
) -> tuple[int, dict]:
    """Crop specific low-confidence or calligraphic lines and read concurrently across parallel GPU VLM slots."""
    import vlm_local

    mgr = vlm_local.get_manager()
    rgb = prep.pil_gray
    w, h = rgb.size
    rescued = 0
    vlm_meta = {}

    sorted_by_y = sorted(
        [(idx, ln["pixels"]) for idx, ln in enumerate(lines) if ln.get("pixels")],
        key=lambda item: (item[1][1] + item[1][3]) / 2.0,
    )
    pos_in_y = {idx: rank for rank, (idx, _) in enumerate(sorted_by_y)}

    batch_tasks: list[dict] = []
    batch_indices: list[int] = []

    for idx in indices:
        if idx < 0 or idx >= len(lines):
            continue
        ln = lines[idx]
        px = ln.get("pixels")
        if not px or len(px) != 4:
            continue
        x0, y0, x1, y1 = (int(v) for v in px)
        lh = max(8, y1 - y0)
        pad_y = max(4, round(lh * 0.42))
        pad_x = max(6, round(lh * 0.35))

        top = max(0, y0 - pad_y)
        bot = min(h, y1 + pad_y)
        rank = pos_in_y.get(idx)
        if rank is not None:
            if rank > 0:
                prev_px = sorted_by_y[rank - 1][1]
                if prev_px[3] <= y0 + lh // 3:
                    top = max(top, (int(prev_px[3]) + y0) // 2)
            if rank + 1 < len(sorted_by_y):
                next_px = sorted_by_y[rank + 1][1]
                if next_px[1] >= y1 - lh // 3:
                    bot = min(bot, (y1 + int(next_px[1])) // 2)

        top = max(0, min(top, y0))
        bot = min(h, max(bot, y1))
        left = max(0, x0 - pad_x)
        right = min(w, x1 + pad_x)
        if right - left < 12 or bot - top < 10:
            continue

        crop_im = rgb.crop((left, top, right, bot)).convert("RGB")
        old_txt = ln.get("text") or ""
        batch_tasks.append({
            "image": crop_im,
            "is_line_crop": True,
            "reference_ocr_text": old_txt,
        })
        batch_indices.append(idx)

    if not batch_tasks:
        return 0, {}

    results = mgr.transcribe_many(batch_tasks)
    for idx, res in zip(batch_indices, results):
        ln = lines[idx]
        old_txt = ln.get("text") or ""
        vlm_meta = {
            "model": res["model"],
            "backend": res["backend"],
            "device": res["device"],
            "device_name": res["device_name"],
        }
        new_txt = " ".join((res.get("text") or "").splitlines()).strip()
        if res["ok"] and new_txt:
            # A line rescue may not silently erase vocalization or replace a
            # substantial reference with a fragment or multiple lines.
            base_old = hybrid.key(old_txt)
            base_new = hybrid.key(new_txt)
            if (len(base_old) >= 12 and not hybrid.odd(old_txt) and
                    not 0.60 <= len(base_new) / len(base_old) <= 1.70) or (
                    base_old == base_new and
                    sum(bool(unicodedata.combining(c)) for c in new_txt) <
                    sum(bool(unicodedata.combining(c)) for c in old_txt)):
                ln["needs_review"] = True
                continue
            ln["waraqa_first"] = old_txt
            ln["waraqa_first_conf"] = ln.get("confidence")
            ln["text"] = new_txt
            ln["confidence"] = 98.0
            ln["decision"] = "nuqta-vlm-line"
            ln["needs_review"] = False
            rescued += 1

    return rescued, vlm_meta


def _build_skipped_manuscript_result(info: dict, ms_verdict: dict) -> dict:
    ms_cfg = ocr_tuning.get_config().get("manuscript_filter") or {}
    placeholder = str(ms_cfg.get("library_page_placeholder") or "").strip()
    info = dict(info)
    info["page_type"] = "manuscript_plate"
    info["manuscript_filter"] = ms_verdict
    flags = list(info.get("flags") or [])
    flags.append(f"تم تجاوز صفحة صورة مخطوطة توثيقية تلقائياً ({ms_verdict.get('reason', 'manuscript')})")
    info["flags"] = flags
    return dict(
        **info,
        text=placeholder,
        regions=[],
        method="skipped_manuscript",
        engine_tier="skipped_manuscript",
        model="Manuscript-Facsimile-Guard",
        provider="Tier 1.5 Visual+Typographic Filter",
        confidence=ms_verdict.get("confidence", 99.0),
        words=[],
        review_queue=[],
    )


def extract(path, n, info, layer, mode, *, skip_manuscripts=None):
    import pymupdf as fitz
    from pdfengine import _box, _layout

    # Serialize native MuPDF operations with hybrid.probe. No page handles escape.
    with hybrid._mu, fitz.open(str(path)) as doc:
        p = doc[n - 1]
        native = info["layer_quality"].get("scan_dpi", 0)
        dpi = preprocess_heritage.choose_adaptive_dpi(
            mode=mode,
            page_width_pt=float(p.rect.width),
            page_height_pt=float(p.rect.height),
            native_scan_dpi=int(native or 0),
            dense_tashkeel_hint=sum(bool(unicodedata.combining(ch)) for ch in layer) > 0.1 * max(1, len(layer)),
        )
        sources = [[i["width"], i["height"]] for i in hybrid.safe_image_info(doc, p)]
        pix = p.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
        raw_im = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        del pix
        visible = []
        if (
            layer.strip()
            and not sources
            and not p.rotation
            and not info["layer_quality"].get("hidden")
            and mode in ("auto", "smart_hybrid")
            and info["layer_quality"].get("reader") == "PDFium"
        ):
            try:
                visible = evidence.visible_spans(p, dpi)
            except Exception as exc:
                info["flags"].append("تعذر فحص الترويسة " + type(exc).__name__)

    # Tier 1: Non-Destructive Heritage Preprocessing on temporary work copy ONLY
    prep = preprocess_heritage.preprocess_page_image(
        raw_im,
        dpi=dpi,
        mode=mode,
        enable_deskew=True,
        enable_illumination_norm=(mode not in ("fast",)),
    )
    del raw_im
    im = prep.pil_gray
    angle = prep.deskew_angle

    info.update(
        dpi=dpi,
        source_images=sources,
        render=list(im.size),
        renderer="PyMuPDF gray + HeritagePreprocess",
        preprocess={
            "deskew_angle": prep.deskew_angle,
            "dark_inverted": prep.dark_inverted,
            "illumination_flattened": prep.illumination_flattened,
            "border_cleaned": prep.border_cleaned,
            "two_columns": prep.two_columns,
            "footnote_y": prep.footnote_y,
            "footnote_conf": prep.footnote_rule_confidence,
        },
    )
    layout = info["layout"] = _layout(im, False)
    layout["deskew_degrees"] = angle
    if prep.two_columns:
        layout["central_gutter"] = True
    flags = info["flags"]

    if prep.is_blank and not layer.strip():
        info["page_type"] = "blank"
        return dict(**info, text="", method="blank", engine_tier="blank", confidence=None, words=[])

    raw_gray_arr = prep.raw_gray if prep.raw_gray is not None else prep.gray

    if not ocr_tuning.cpu_only(mode):
        import vlm_local
        status = vlm_local.vlm_hardware_status()
        if not status.get("available"):
            flags.append("Nuqta غير متاح، استُخدم مسار OCR المحلي • " + str(status.get("reason", ""))[:120])
            mode = "cpu_fast"
    else:
        mode = "cpu_fast"

    # Direct High-Occupancy GPU Route for `vlm_max` mode (after fast Tier 1.5 Manuscript Facsimile Guard!)
    if mode == "vlm_max":
        ms_chk = manuscript_detector.detect_manuscript_page(
            pdf_path=path,
            page_no=n,
            raw_gray=raw_gray_arr,
            norm_gray=prep.gray,
            layer_text=layer,
            pdf_images_count=max(int(info.get("images") or 0), len(sources)),
            uncovered_image=bool(info.get("uncovered_image")),
            precomputed_waraqa_lines=None,
            skip_enabled_override=skip_manuscripts,
        )
        info["manuscript_filter"] = ms_chk
        if ms_chk.get("is_manuscript"):
            return _build_skipped_manuscript_result(info, ms_chk)

        try:
            vlm_out = _run_vlm_full_page(prep)
            if vlm_out and vlm_out["text"].strip():
                manuscript_detector.record_if_section_divider(path, n, vlm_out["text"])
                info.update(
                    model=f"{vlm_out['model']} ({vlm_out['backend']}:{vlm_out['device']})",
                    provider=f"{vlm_out['backend']} ({vlm_out['device_name'] or vlm_out['device']})",
                    regions=vlm_out["regions"],
                    engine_tier="nuqta_vlm",
                    vlm_pass=vlm_out["pass_used"],
                    vlm_seconds=vlm_out["vlm_seconds"],
                    review_queue=[],
                )
                return dict(
                    **info,
                    text=vlm_out["text"],
                    method="nuqta_vlm",
                    confidence=98.5,
                    words=[],
                )
            flags.append("تعذرت قراءة Nuqta الكاملة، يلزم التحقق من القراءة البديلة")
        except Exception as vexc:
            flags.append("تراجع آمن من Nuqta VLM إلى Waraqa • " + type(vexc).__name__)

    # Tier 2: Lock-Free Parallel Waraqa 0.1.2 ONNX Multi-Scale Fast Path
    a = prep.gray
    h, w = a.shape
    ghost_dropped = 0

    reader = model()
    ordered, geometry = regions(
        a,
        reader,
        layout,
        prep_footnote_y=(prep.footnote_y if prep.footnote_rule_confidence >= 0.65 else None),
    )
    if not ordered:
        # Check if an undetectable dense handwritten page was actually a manuscript plate before invoking VLM
        ms_empty = manuscript_detector.detect_manuscript_page(
            pdf_path=path,
            page_no=n,
            raw_gray=raw_gray_arr,
            norm_gray=prep.gray,
            layer_text=layer,
            pdf_images_count=max(int(info.get("images") or 0), len(sources)),
            uncovered_image=bool(info.get("uncovered_image")),
            precomputed_waraqa_lines=None,
            skip_enabled_override=skip_manuscripts,
        )
        if ms_empty.get("is_manuscript"):
            return _build_skipped_manuscript_result(info, ms_empty)

        if mode not in ("cpu_fast", "fast", "vlm_max"):
            vlm_out = _run_vlm_full_page(prep)
            if vlm_out and vlm_out["text"].strip():
                manuscript_detector.record_if_section_divider(path, n, vlm_out["text"])
                info.update(
                    model=f"{vlm_out['model']} ({vlm_out['backend']}:{vlm_out['device']})",
                    provider=f"{vlm_out['backend']} ({vlm_out['device_name'] or vlm_out['device']})",
                    regions=vlm_out["regions"],
                    engine_tier="nuqta_vlm",
                    review_queue=[],
                )
                return dict(**info, text=vlm_out["text"], method="nuqta_vlm", confidence=98.5, words=[])
        raise ValueError("no lines")

    images = [a[y:v, x:u] for _, (x, y, u, v) in ordered]
    cut = next((i for i, (role, _) in enumerate(ordered) if role == "notes"), len(images))
    output = read(reader, images[:cut], 32) + read(reader, images[cut:], 16)

    def detector_size(height):
        ratio = min(1, reader.finder.settings.long_side / max(height, w))
        return [max(32, round(int(v * ratio) / 32) * 32) for v in (w, height)]

    geometry["detector_inputs"] = [detector_size(h)]
    if "body_redetected" in geometry:
        geometry["detector_inputs"].extend(
            detector_size(v) for v in (geometry["separator"], h - geometry["separator"])
        )
    det_prov = reader.finder.session.get_providers()[0] if reader.finder is not None else "CPUExecutionProvider"
    prov_lbl = "ONNX DirectML GPU + CPU" if "Dml" in det_prov else "ONNX Multi-Core CPU"
    info.update(
        model="Waraqa " + reader.version + " (v2.1.0 multi-scale)",
        provider=prov_lbl,
        geometry=geometry,
        detector_limit=reader.finder.settings.long_side,
    )

    lines = []
    raw_waraqa_for_ms: list[dict] = []
    review = []
    inputs = list(zip(ordered, output, images))
    scaled = {}
    roles = []
    for idx, ((role, (x, y, u, v)), (rec, dims), img) in enumerate(inputs):
        s, conf = rec.text, rec.confidence
        if role == "page" and y < 0.085 * h:
            role = "header"
        if role == "page" and y > 0.91 * h:
            role = "footer"
        roles.append(role)
        needs_retry = (
            not s
            or conf < 0.94
            or role == "header"
            or (dims[0] < 320 and len(s.split()) >= 3)
            or hybrid.odd(s)
            or dims[0] >= reader.max_width
            or "\ufffd" in s
        )
        if needs_retry and len(scaled) < 10 and img.size < 1_500_000:
            scaled[idx] = cv2.resize(img, None, fx=1.25, fy=1.0, interpolation=cv2.INTER_CUBIC)

    # Batch up to ten line checks instead of ten ONNX round trips.
    retries = dict(zip(scaled, read(reader, list(scaled.values()), 10)))
    del scaled
    for idx, ((_, (x, y, u, v)), (rec, dims), img) in enumerate(inputs):
        role = roles[idx]
        s, conf = rec.text, rec.confidence
        if s and s.strip():
            raw_waraqa_for_ms.append({
                "pixels": [x, y, u, v],
                "confidence": round(conf * 100, 2),
                "text": s.strip(),
            })
        line = dict(
            role=role,
            box=_box((x, y, u - x, v - y), im.size, (0, 0, 1, 1), 0, angle),
            pixels=[x, y, u, v],
            input=dims,
            confidence=round(conf * 100, 2),
            text=s,
            visual=rec.visual,
        )
        if idx in retries:
            alt, alt_dims = retries[idx]
            line["retry125"] = alt.text
            line["retry125_conf"] = round(alt.confidence * 100, 2)
            sane_len = (not s) or (0.75 <= len(alt.text) / max(1, len(s)) <= 1.35)
            broken_orig = (not s) or hybrid.odd(s) or ("\ufffd" in s)
            orig_marks = sum(unicodedata.combining(c) > 0 for c in s)
            alt_marks = sum(unicodedata.combining(c) > 0 for c in alt.text)
            min_gain = 0.015 if (role == "header" or conf < 0.90) else 0.025
            keeps_marks = broken_orig or alt_marks >= orig_marks
            if alt.text.strip() and not hybrid.odd(alt.text) and sane_len and keeps_marks and (
                broken_orig or alt.confidence >= conf + min_gain
            ):
                line["ocr_first"] = s
                line["ocr_first_conf"] = round(conf * 100, 2)
                line["decision"] = "multiscale-fx125"
                line["input"] = alt_dims
                line["confidence"] = round(alt.confidence * 100, 2)
                line["visual"] = alt.visual
                s = alt.text
                conf = alt.confidence
                line["text"] = s
        if conf < 0.90 or hybrid.odd(s) or not s or "\ufffd" in s:
            line["needs_review"] = True
            line["odd_chars"] = bool(hybrid.odd(s))

        # Tier 4a: Filter ghost ornaments
        is_ghost, _ghost_reason = ocr_arbitrate.detect_ghost_ornaments(
            img, line["text"], line["confidence"], [x, y, u, v], (h, w)
        )
        if is_ghost:
            ghost_dropped += 1
            continue

        # Tier 4b: Canonicalize Arabic combining marks
        line["text"] = ocr_arbitrate.canonicalize_arabic_marks(line["text"])
        lines.append(line)

    if geometry["route"] in ("page", "page-with-notes"):
        margins = ocr_arbitrate.mark_side_notes(lines, w, h)
        if margins:
            flags.append("هوامش جانبية مفصولة للمراجعة")
            geometry["side_notes"] = margins

    if ghost_dropped:
        info["ghost_ornaments_filtered"] = ghost_dropped

    # Tier 1.5 Manuscript Facsimile Guard (zero extra Waraqa cost — reuses `raw_waraqa_for_ms` directly!)
    ms_chk = manuscript_detector.detect_manuscript_page(
        pdf_path=path,
        page_no=n,
        raw_gray=raw_gray_arr,
        norm_gray=prep.gray,
        layer_text=layer,
        pdf_images_count=max(int(info.get("images") or 0), len(sources)),
        uncovered_image=bool(info.get("uncovered_image")),
        precomputed_waraqa_lines=raw_waraqa_for_ms,
        skip_enabled_override=skip_manuscripts,
    )
    info["manuscript_filter"] = ms_chk
    if ms_chk.get("is_manuscript"):
        return _build_skipped_manuscript_result(info, ms_chk)

    if visible and not angle and not prep.dark_inverted and geometry["route"] in ("page", "page-with-notes"):
        trial = copy.deepcopy(lines)
        try:
            evidence.verify(
                trial, a, visible, reader, read, lambda rect: _box(rect, im.size, (0, 0, 1, 1), 0, 0), layer
            )
            lines = trial
        except Exception as exc:
            flags.append("تعذر التحقق الموضعي " + type(exc).__name__)

    # Tier 4c & Tier 3: Adaptive Complexity Classification & Nuqta-4B VLM Arbitration!
    waraqa_parts = [q["text"] for q in lines if q["text"]]
    waraqa_joined = "\n".join(waraqa_parts)
    manuscript_detector.record_if_section_divider(path, n, waraqa_joined)

    arb = ocr_arbitrate.classify_page_complexity(
        mode=mode,
        waraqa_lines=lines,
        page_shape=(h, w),
        illumination_flattened=prep.illumination_flattened,
        two_columns=(prep.two_columns or geometry["route"] in ("columns", "spread")),
    )
    if arb["decision"] == "cpu_line_check":
        from pdfengine import recognize_cpu_line
        for idx in arb["rescue_line_indices"]:
            line = lines[idx]
            x, y, u, v = line["pixels"]
            try:
                alt, score = recognize_cpu_line(im.crop((x, y, u, v)), dpi)
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                flags.append("تعذر تدقيق السطر " + str(exc)[:90])
                break
            ocr_arbitrate.compare_cpu_line(line, alt, score)
    info["arbitration"] = arb
    engine_tier = "waraqa"
    method_used = "waraqa"

    # vlm_max already attempted the full image, including model retries.
    if arb["decision"] == "vlm_full_page" and mode != "vlm_max":
        try:
            sep_y = geometry.get("separator") or (prep.footnote_y if prep.footnote_rule_confidence >= 0.65 else None)
            vlm_out = _run_vlm_full_page(prep, sep_y=sep_y, reference_ocr_text=waraqa_joined)
            if vlm_out and vlm_out["text"].strip():
                if waraqa_joined.strip():
                    info["alternatives"].append({"text": waraqa_joined, "model": info["model"]})
                info.update(
                    model=f"{vlm_out['model']} ({vlm_out['backend']}:{vlm_out['device']})",
                    provider=f"{vlm_out['backend']} ({vlm_out['device_name'] or vlm_out['device']})",
                    regions=vlm_out["regions"],
                    engine_tier="nuqta_vlm",
                    vlm_pass=vlm_out["pass_used"],
                    vlm_seconds=vlm_out["vlm_seconds"],
                    review_queue=[],
                )
                return dict(
                    **info,
                    text=vlm_out["text"],
                    method="nuqta_vlm",
                    confidence=98.5,
                    words=[],
                )
        except Exception as vexc:
            flags.append("تعذر Nuqta VLM الكامل، استُخدم مسار Waraqa الآمن • " + type(vexc).__name__)

    elif arb["decision"] == "vlm_selective_lines" and arb["rescue_line_indices"]:
        try:
            rescued_cnt, vlm_meta = _rescue_lines_with_vlm(prep, lines, arb["rescue_line_indices"])
            if rescued_cnt > 0:
                engine_tier = "hybrid_vlm"
                method_used = "hybrid_vlm"
                info["vlm_rescued_lines"] = rescued_cnt
                info["model"] = f"Waraqa {reader.version} + {vlm_meta.get('model', 'Nuqta-4B')} ({vlm_meta.get('device', 'GPU')})"
                info["provider"] = f"Hybrid ONNX + {vlm_meta.get('backend', 'vulkan_gpu')}"
        except Exception as vexc:
            flags.append("تعذر تصحيح السطور بـ Nuqta VLM • " + type(vexc).__name__)

    info["review_queue"] = evidence.audit(lines, review)
    parts = [q["text"] for q in lines if q["text"]]
    text = "\n".join(parts)
    if not text.strip():
        raise ValueError("empty OCR")

    if len(lines) <= 2 and lines and min(l["confidence"] for l in lines) < 80:
        flags.append("صفحة زخرفية أو خط فني • يلزم التحقق البصري قبل الاعتماد")
    if review:
        flags.append("راجع الأسطر المحددة في سجل الصفحة")
    if geometry["route"] in ("columns", "spread", "table-review"):
        flags.append("تحقق من ترتيب الكتل والأعمدة")
    if len(set(parts)) < len(parts):
        flags.append("يوجد تكرار محتمل، حُفظ كما قرئ")

    info.update(
        regions=lines,
        review=review,
        engine_tier=engine_tier,
        dense_marks=sum(unicodedata.combining(c) > 0 for c in text) > 0.12 * len(text),
    )
    if layer.strip():
        distance = Lev.normalized_distance("".join(layer.split()), "".join(info.get("ocr_original", text).split()))
        info["layer_distance"] = distance
        if (
            mode in ("auto", "smart_hybrid")
            and distance <= 0.015
            and not info["layer_quality"].get("hidden")
            and not info["layer_quality"].get("digital_rejected")
            and not hybrid.odd(text)
            and sum(bool(unicodedata.combining(c)) for c in layer) >= sum(bool(unicodedata.combining(c)) for c in text)
            and not info["uncovered_image"]
            and not info["layer_quality"].get("suspect_chars")
            and not hybrid.odd(layer)
        ):
            import qalam_bridge
            clean_layer = qalam_bridge.decompose_presentation_forms(layer)
            info["alternatives"] = [dict(text=text, model=info["model"])]
            info["region_offsets"] = "alternative"
            info["model"] = "pdf"
            info["engine_tier"] = "pdf"
            return dict(**info, text=clean_layer, method="pdf", confidence=99.0, words=[])
        info["alternatives"].append(dict(text=layer, model="pdf"))
        flags.append("احتُفظ بطبقة النص للمقارنة")

    mean_c = round(statistics.mean(l["confidence"] for l in lines), 2) if lines else 0.0
    return dict(**info, text=text, method=method_used, confidence=mean_c, words=[])
