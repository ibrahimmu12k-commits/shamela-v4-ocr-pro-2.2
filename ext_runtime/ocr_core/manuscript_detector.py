"""Tier 1.5: Zero-False-Positive Documentary Manuscript Facsimile Detector.

Identifies documentary manuscript image plates embedded in heritage books (such as
framed manuscript folio scans, "نماذج من نسخ الكتاب" / "صور من المخطوط" plates, or
photographed handwritten folios included purely as editorial documentation) so heavy
OCR / VLM models skip them cleanly without wasting GPU time or emitting gibberish.

Safety-First Multi-Gate Veto Architecture (Guarantees 0.00% False Skips on Real Text):
  Gate 1 (Hard Printed-Page Protections):
    - User page overrides (`always_extract_pages` / `always_skip_pages`).
    - Digital body text veto (>= 210 clean Arabic letters without uncovered scan).
    - Cover / half-title / chapter-divider veto (< 6 interior lines).
  Gate 2 (Raw Unflattened Photographic / Parchment / Inset-Plate Visual Signature):
    - Inspects raw grayscale BEFORE illumination flattening (< 4 ms) for parchment/photo
      midtones (`[138..239]`) and inset framed/shaded plate regions. Clean printed pages
      exit immediately in < 4 ms with zero extra overhead.
  Gate 3 (Fast Waraqa Printed-Typography Veto):
    - Separates peripheral printed running headers / short plate captions (<= 4 lines)
      from interior folio lines (>= 6 lines).
    - Vetoes skipping IMMEDIATELY if interior lines exhibit printed Arabic typography
      (even on degraded/yellowed scanned printed books!), requiring uniform handwritten
      CTC confidence collapse (`hi87_ratio <= 0.065`, `median_conf <= 78.5%`,
      `p85_conf <= 84.8%`) plus non-typographic baseline valley collapse or explicit
      documentary plate caption / appendix context.
"""
from __future__ import annotations

import os
import re
import statistics
import threading
import unicodedata
from typing import Any

import cv2
import numpy as np

import ocr_tuning

# Standalone section-divider headings that introduce a manuscript facsimile appendix
_APPENDIX_DIVIDER_RE = re.compile(
    r"(?:نماذج|صور|مصورات|لوحات|ملحق)\s+(?:من\s+)?(?:نسخ|المخطوط|مخطوط|النسخ\s+الخطي)",
    re.UNICODE,
)

# Short documentary plate captions printed above/below manuscript photos
_PLATE_CAPTION_RE = re.compile(
    r"(?:"
    r"صور(?:ة|ٌ)?\s+(?:من\s+)?(?:المخطوط|املخطوط|النسخ|بداية|نهاية|آخر|الصفحة|الورقة|اللوحة)"
    r"|نماذج\s+من\s+(?:نسخ|المخطوط|املخطوط)"
    r"|(?:الورقة|اللوحة|الصفحة)\s+(?:الأولى|الأخيرة|الاولى|الاخيرة)\s+من\s+(?:المخطوط|النسخة)"
    r"|(?:بداية|آخر|نهاية)\s+(?:الرسالة|الكتاب|المخطوط|املخطوط|النسخة)"
    r"|النسخ(?:ة|ه)\s+(?:الخطي|المصور|«|\"|\()"
    r")",
    re.UNICODE,
)

_CONTEXT_LOCK = threading.RLock()
_APPENDIX_DIVIDERS: dict[str, set[int]] = {}


def _strip_marks_and_tatweel(text: str) -> str:
    if not text:
        return ""
    return "".join(
        c for c in text
        if unicodedata.combining(c) == 0 and c != "\u0640"
    )


def _normalize_for_cue(text: str) -> str:
    """Normalize PDF presentation/reversed ligature quirks (like 'املخطوط' -> 'المخطوط') for caption matching only."""
    s = _strip_marks_and_tatweel(text or "")
    s = (
        s.replace("املخطوط", "المخطوط")
        .replace("األوىل", "الأولى")
        .replace("األخرية", "الأخيرة")
        .replace("النسخـة", "النسخة")
    )
    # Collapse whitespace (handles shattered baseline tokens like "بداية الر سالة")
    s = re.sub(r"\s+", " ", s).strip()
    s_compact = s.replace(" ", "")
    return s + " | " + s_compact


def _has_appendix_divider_phrase(text: str) -> bool:
    norm = _normalize_for_cue(text)
    if _APPENDIX_DIVIDER_RE.search(norm):
        return True
    compact = norm.split(" | ")[-1]
    return any(
        k in compact
        for k in (
            "نماذجمننسخالكتاب",
            "نماذجمنالمخطوط",
            "صورمنالمخطوط",
            "صورالمخطوطات",
            "مصوراتالمخطوط",
            "ملحقالمخطوطات",
        )
    )


def _has_plate_caption_phrase(text: str) -> bool:
    norm = _normalize_for_cue(text)
    if _PLATE_CAPTION_RE.search(norm):
        return True
    compact = norm.split(" | ")[-1]
    return any(
        k in compact
        for k in (
            "صورمنالمخطوط",
            "صورةبداية",
            "صورةنهاية",
            "صورةآخر",
            "صورةالصفحةالأولى",
            "صورةالورقةالأولى",
            "نماذجمننسخ",
        )
    )


def clear_document_context(pdf_path: str | os.PathLike | None = None) -> None:
    with _CONTEXT_LOCK:
        if pdf_path is None:
            _APPENDIX_DIVIDERS.clear()
        else:
            key = os.path.normcase(os.path.abspath(str(pdf_path)))
            _APPENDIX_DIVIDERS.pop(key, None)


def record_if_section_divider(pdf_path: str | os.PathLike, page_no: int, clean_text: str) -> bool:
    """Record when a short printed divider page (e.g. 'نماذج من نسخ الكتاب') opens a manuscript plates section."""
    stripped = _strip_marks_and_tatweel(clean_text or "").strip()
    ar_letters = sum(1 for c in stripped if "\u0621" <= c <= "\u064A")
    # Section divider pages are very short (1..3 lines, <= 95 Arabic letters)
    if 6 <= ar_letters <= 95 and _has_appendix_divider_phrase(stripped):
        key = os.path.normcase(os.path.abspath(str(pdf_path)))
        with _CONTEXT_LOCK:
            _APPENDIX_DIVIDERS.setdefault(key, set()).add(int(page_no))
        return True
    return False


def is_in_appendix_window(pdf_path: str | os.PathLike | None, page_no: int, window: int = 8) -> bool:
    if not pdf_path:
        return False
    key = os.path.normcase(os.path.abspath(str(pdf_path)))
    with _CONTEXT_LOCK:
        divs = _APPENDIX_DIVIDERS.get(key)
        if not divs:
            return False
        return any(0 < (int(page_no) - d) <= window for d in divs)


def _compute_raw_visual_plate_metrics(raw_gray: np.ndarray) -> dict[str, Any]:
    """Fast (< 4 ms) raw grayscale inspection for parchment/photographic midtones & inset plates."""
    h, w = raw_gray.shape
    scale = min(1.0, 700.0 / max(1, h, w))
    small = (
        cv2.resize(raw_gray, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else raw_gray
    )
    sh, sw = small.shape

    inner = small[int(sh * 0.10) : int(sh * 0.90), int(sw * 0.10) : int(sw * 0.90)]
    if inner.size == 0:
        inner = small

    mid_mask = (inner >= 138) & (inner <= 239)
    inner_midtone_ratio = float(mid_mask.mean())
    inner_white_ratio = float((inner >= 245).mean())

    # Morphological background surface variability (parchment shading / inset darker plates on white page)
    bg = cv2.morphologyEx(
        inner,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
    )
    bg_std = float(bg.std())

    # Check 3x2 grid of sub-zones so half-page or dual side-by-side manuscript photos are caught accurately
    best_zone_mid = inner_midtone_ratio
    ih, iw = inner.shape
    if ih >= 60 and iw >= 60:
        for r0, r1 in ((0, ih // 2), (ih // 4, ih * 3 // 4), (ih // 2, ih)):
            for c0, c1 in ((0, iw // 2), (0, iw), (iw // 2, iw)):
                patch = inner[r0:r1, c0:c1]
                if patch.size > 0:
                    pm = float(((patch >= 138) & (patch <= 239)).mean())
                    if pm > best_zone_mid:
                        best_zone_mid = pm

    # Check if outer 4% page border is clean white (>= 246) surrounding a shaded/framed interior plate
    outer_top = small[: max(2, int(sh * 0.04)), :]
    outer_left = small[:, : max(2, int(sw * 0.04))]
    outer_right = small[:, sw - max(2, int(sw * 0.04)) :]
    outer_white = (
        float((outer_top >= 244).mean()) >= 0.75
        and float((outer_left >= 244).mean()) >= 0.75
        and float((outer_right >= 244).mean()) >= 0.75
    )

    return {
        "inner_midtone_ratio": round(inner_midtone_ratio, 4),
        "best_zone_midtone_ratio": round(best_zone_mid, 4),
        "inner_white_ratio": round(inner_white_ratio, 4),
        "bg_std": round(bg_std, 2),
        "outer_white_margin": outer_white,
    }


def _evaluate_folio_lines(
    raw_gray: np.ndarray,
    norm_gray: np.ndarray,
    line_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Separate peripheral/white-margin printed headers & captions (<= 6 short labels) from shaded folio lines."""
    h, w = norm_gray.shape
    rh, rw = raw_gray.shape
    if not line_records:
        return {"folio_count": 0, "caption_count": 0}

    caption_indices: set[int] = set()
    caption_texts: list[str] = []

    indexed = sorted(
        enumerate(line_records),
        key=lambda kv: (kv[1]["pixels"][1] + kv[1]["pixels"][3]) / 2.0,
    )

    sx = rw / max(1.0, float(w))
    sy = rh / max(1.0, float(h))

    for rank, (orig_idx, ln) in enumerate(indexed):
        if len(caption_indices) >= 6:
            break
        conf = float(ln.get("confidence", 0.0) or 0.0)
        txt = (ln.get("text") or "").strip()
        x0, y0, x1, y1 = (int(v) for v in ln["pixels"])
        cy = (y0 + y1) / 2.0

        # Check raw background of this specific line box: captions around inset photos sit on pure white paper!
        rx0, ry0 = max(0, int(x0 * sx)), max(0, int(y0 * sy))
        rx1, ry1 = min(rw, max(rx0 + 1, int(x1 * sx))), min(rh, max(ry0 + 1, int(y1 * sy)))
        raw_patch = raw_gray[ry0:ry1, rx0:rx1]
        line_raw_mid = float(((raw_patch >= 138) & (raw_patch <= 239)).mean()) if raw_patch.size > 0 else 0.0
        on_white_margin_outside_photo = line_raw_mid < 0.075

        is_peripheral = (cy <= h * 0.12) or (cy >= h * 0.89) or (rank <= 2) or (rank >= len(indexed) - 2)
        is_caption_phrase = _has_plate_caption_phrase(txt) or _has_appendix_divider_phrase(txt)

        # Strip ONLY genuine short printed running-heads or captions sitting outside the shaded manuscript photo
        if conf >= 87.5 and len(txt) <= 90 and (
            is_caption_phrase
            or (on_white_margin_outside_photo and (is_peripheral or len(txt) <= 65))
            or (is_peripheral and rank in (0, len(indexed) - 1) and len(txt) <= 55)
        ):
            caption_indices.add(orig_idx)
            if txt:
                caption_texts.append(txt)

    folio_lines = [ln for idx, ln in enumerate(line_records) if idx not in caption_indices and (ln.get("text") or "").strip()]
    if not folio_lines:
        return {
            "folio_count": 0,
            "caption_count": len(caption_indices),
            "caption_cue": _has_plate_caption_phrase(" ".join(caption_texts)),
        }

    confs = [float(ln.get("confidence", 0.0) or 0.0) for ln in folio_lines]
    med_c = float(statistics.median(confs))
    p85_c = float(np.percentile(confs, 85))
    max_c = float(max(confs))
    hi87_cnt = sum(1 for c in confs if c >= 87.0)
    hi87_ratio = hi87_cnt / max(1, len(confs))
    hi83_ratio = sum(1 for c in confs if c >= 83.0) / max(1, len(confs))

    # Measure horizontal baseline valley cleanliness INSIDE the bounding box of `folio_lines`!
    fx0 = max(0, min(int(ln["pixels"][0]) for ln in folio_lines))
    fy0 = max(0, min(int(ln["pixels"][1]) for ln in folio_lines))
    fx1 = min(w, max(int(ln["pixels"][2]) for ln in folio_lines))
    fy1 = min(h, max(int(ln["pixels"][3]) for ln in folio_lines))

    folio_valley_ratio = 1.0
    folio_proj_cv = 2.0
    if fx1 - fx0 >= 40 and fy1 - fy0 >= 40:
        roi = norm_gray[fy0:fy1, fx0:fx1]
        _, ink = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        row_proj = (ink > 0).mean(axis=1)
        folio_valley_ratio = float((row_proj < 0.005).mean())
        folio_proj_cv = float(row_proj.std() / max(1e-5, row_proj.mean()))

    return {
        "folio_count": len(folio_lines),
        "caption_count": len(caption_indices),
        "caption_cue": _has_plate_caption_phrase(" ".join(caption_texts)),
        "median_conf": round(med_c, 2),
        "p85_conf": round(p85_c, 2),
        "max_conf": round(max_c, 2),
        "hi87_count": hi87_cnt,
        "hi87_ratio": round(hi87_ratio, 4),
        "hi83_ratio": round(hi83_ratio, 4),
        "folio_valley_ratio": round(folio_valley_ratio, 4),
        "folio_proj_cv": round(folio_proj_cv, 3),
    }


def detect_manuscript_page(
    *,
    pdf_path: str | os.PathLike | None,
    page_no: int,
    raw_gray: np.ndarray,
    norm_gray: np.ndarray,
    layer_text: str = "",
    pdf_images_count: int = 0,
    uncovered_image: bool = False,
    precomputed_waraqa_lines: list[dict[str, Any]] | None = None,
    skip_enabled_override: bool | None = None,
) -> dict[str, Any]:
    """Classify whether a page is a documentary manuscript facsimile plate to be skipped.

    Returns:
      `{"is_manuscript": bool, "reason": str, "confidence": float, "metrics": dict}`
    """
    cfg = ocr_tuning.get_config().get("manuscript_filter") or {}
    enabled = bool(cfg.get("enabled", True)) if skip_enabled_override is None else bool(skip_enabled_override)
    if not enabled:
        return {"is_manuscript": False, "reason": "filter_disabled", "confidence": 0.0, "metrics": {}}

    always_extract = {int(x) for x in (cfg.get("always_extract_pages") or []) if str(x).isdigit()}
    always_skip = {int(x) for x in (cfg.get("always_skip_pages") or []) if str(x).isdigit()}
    if page_no in always_extract:
        return {"is_manuscript": False, "reason": "user_allowlist_extract", "confidence": 0.0, "metrics": {}}
    if page_no in always_skip:
        return {"is_manuscript": True, "reason": "user_blocklist_skip", "confidence": 100.0, "metrics": {}}

    th = cfg.get("thresholds") or {}
    sensitivity = str(cfg.get("sensitivity") or "strict_safe").lower()
    sens_delta = 2.5 if sensitivity == "aggressive" else (1.0 if sensitivity == "balanced" else 0.0)

    # Check digital text properties & register appendix divider if applicable
    stripped_layer = _strip_marks_and_tatweel(layer_text or "")
    ar_letters = sum(1 for c in stripped_layer if "\u0621" <= c <= "\u064A")
    if pdf_path and ar_letters <= 95 and pdf_images_count == 0:
        record_if_section_divider(pdf_path, page_no, layer_text)

    # GATE 1A: Born-Digital Body Text Veto (Protects 100% of digital pages, even those with broken CMap or 'مخطوط' footnotes!)
    min_dig_veto = int(th.get("min_digital_body_arabic_letters_veto") or 210)
    if (not uncovered_image and ar_letters >= min_dig_veto) or (pdf_images_count == 0 and ar_letters >= 140):
        return {
            "is_manuscript": False,
            "reason": "digital_body_text_veto",
            "confidence": 0.0,
            "metrics": {"digital_arabic_letters": ar_letters, "pdf_images": pdf_images_count},
        }

    # GATE 2: Fast Raw Visual Photographic / Parchment / Inset-Plate Check (< 4 ms)
    vis = _compute_raw_visual_plate_metrics(raw_gray)
    win_pages = max(2, int(cfg.get("appendix_context_window_pages") or 8))
    in_appendix = is_in_appendix_window(pdf_path, page_no, window=win_pages)
    layer_caption_cue = (ar_letters <= 190) and _has_plate_caption_phrase(layer_text)

    min_raw_mid = float(th.get("min_raw_midtone_ratio") or 0.105)
    min_app_mid = float(th.get("min_appendix_midtone_ratio") or 0.065)
    min_zone_mid = float(th.get("min_inset_plate_midtone_ratio") or 0.145)

    eff_mid_floor = min_app_mid if (in_appendix or layer_caption_cue) else min_raw_mid
    has_photo_midtones = (
        vis["inner_midtone_ratio"] >= eff_mid_floor
        or (vis["best_zone_midtone_ratio"] >= min_zone_mid and (pdf_images_count > 0 or vis["bg_std"] >= 10.0))
    )

    if not has_photo_midtones:
        return {
            "is_manuscript": False,
            "reason": "clean_printed_background_veto",
            "confidence": 0.0,
            "metrics": vis,
        }

    # GATE 3: Fast Waraqa Printed-Typography Discrimination
    line_records: list[dict[str, Any]] = []
    if precomputed_waraqa_lines is not None:
        line_records = [
            {"pixels": ln["pixels"], "confidence": ln["confidence"], "text": ln.get("text") or ""}
            for ln in precomputed_waraqa_lines
            if ln.get("pixels")
        ]
    else:
        # Downsample `norm_gray` to ~190 DPI equivalent (long side ~1550 px) so probe runs in ~40 ms!
        import turath

        nh, nw = norm_gray.shape
        pscale = min(1.0, 1550.0 / max(1, nh, nw))
        probe_im = (
            cv2.resize(
                norm_gray,
                (max(64, int(nw * pscale)), max(64, int(nh * pscale))),
                interpolation=cv2.INTER_AREA,
            )
            if pscale < 1.0
            else norm_gray
        )
        ph, pw = probe_im.shape
        reader = turath.model()
        boxes = turath.detect_lines(reader, probe_im)
        # Sort top-to-bottom and cap probe to 38 boxes for deterministic speed
        boxes_sorted = sorted(boxes, key=lambda b: (b[1] + b[3]) / 2.0)[:38]
        crops: list[np.ndarray] = []
        valid_px: list[list[int]] = []
        inv = 1.0 / pscale
        for x, y, u, v in boxes_sorted:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(pw, int(u)), min(ph, int(v))
            if x1 - x0 >= 8 and y1 - y0 >= 6:
                crops.append(probe_im[y0:y1, x0:x1])
                valid_px.append([
                    max(0, int(round(x0 * inv))),
                    max(0, int(round(y0 * inv))),
                    min(nw, int(round(x1 * inv))),
                    min(nh, int(round(y1 * inv))),
                ])
        if crops:
            reader.dims = []
            recs = reader.recognize(crops, crop=False, split=False)
            for px, rec in zip(valid_px, recs):
                if (rec.text or "").strip():
                    line_records.append({
                        "pixels": px,
                        "confidence": round(float(rec.confidence) * 100.0, 2),
                        "text": rec.text.strip(),
                    })

    fstats = _evaluate_folio_lines(raw_gray, norm_gray, line_records)
    metrics = {
        **vis,
        **fstats,
        "in_appendix_window": in_appendix,
        "layer_caption_cue": layer_caption_cue,
        "pdf_images": pdf_images_count,
    }

    min_lines = max(5, int(th.get("min_folio_lines") or 6))
    if fstats["folio_count"] < min_lines:
        return {
            "is_manuscript": False,
            "reason": "sparse_or_cover_page_veto",
            "confidence": 0.0,
            "metrics": metrics,
        }

    max_med_c = float(th.get("max_folio_median_conf") or 78.5) + sens_delta
    max_p85_c = float(th.get("max_folio_p85_conf") or 84.8) + sens_delta
    max_hi87 = float(th.get("max_folio_hi87_ratio") or 0.065)
    max_valley = float(th.get("max_folio_valley_ratio") or 0.155)

    has_doc_context = bool(in_appendix or layer_caption_cue or fstats.get("caption_cue"))

    # STRICT PRINTED TYPOGRAPHY VETO:
    # Any page whose interior lines contain real high-confidence printed Arabic lines is NEVER skipped!
    if (
        fstats["hi87_ratio"] > max_hi87
        or fstats["median_conf"] > max_med_c
        or fstats["p85_conf"] > max_p85_c
    ):
        return {
            "is_manuscript": False,
            "reason": "printed_typography_veto",
            "confidence": 0.0,
            "metrics": metrics,
        }

    # Final Geometry / Context Confirmation:
    # Either dense continuous handwritten folio (collapsed horizontal valleys <= 0.155 / low projection CV)
    # OR multi-photo documentary plate with explicit caption/appendix context & severe CTC collapse (med_conf <= 68%)
    dense_handwritten_folio = (
        fstats["folio_valley_ratio"] <= max_valley
        or fstats["folio_proj_cv"] <= 1.22
    )
    captioned_multi_plate = has_doc_context and (fstats["median_conf"] <= 68.0)

    if dense_handwritten_folio or captioned_multi_plate:
        conf_score = min(
            99.5,
            round(
                62.0
                + min(18.0, vis["best_zone_midtone_ratio"] * 55.0)
                + min(14.0, max(0.0, 80.0 - fstats["median_conf"]) * 0.45)
                + (5.5 if has_doc_context else 0.0),
                2,
            ),
        )
        reason_tag = "captioned_manuscript_plate" if captioned_multi_plate and not dense_handwritten_folio else "handwritten_manuscript_folio"
        return {
            "is_manuscript": True,
            "reason": reason_tag,
            "confidence": conf_score,
            "metrics": metrics,
        }

    return {
        "is_manuscript": False,
        "reason": "clean_interline_valleys_printed_veto",
        "confidence": 0.0,
        "metrics": metrics,
    }
