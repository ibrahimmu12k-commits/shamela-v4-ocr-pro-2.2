"""Tier 4: Adaptive Visual Arbitration, Ghost-Ornament Filter & Arabic Diacritic Guardian.

Strictly adheres to Zero-Hallucination & Heritage Orthography Preservation:
1. `canonicalize_arabic_marks`: Removes physically impossible duplicate consecutive
   identical harakat on a single base letter and normalizes compound clusters
   (e.g., Shadda + Harakah) to Unicode NFC WITHOUT adding or dropping any printed
   diacritic and WITHOUT altering classical spelling (`ي/ى`, `ة/ه`, `ﷺ`, `ﷻ`, `﷽`, `﴿ ﴾`).
2. `detect_ghost_ornaments`: Filters out phantom CTC lines triggered by arabesque page
   borders, floral chapter dividers, and decorative stamps so zero ghost lines enter Layer 2.
3. `classify_page_complexity`: Routes pages and individual lines dynamically between
   the fast ONNX path (`Waraqa 0.1.2`) and `Nuqta-4B VLM` (`Vulkan0` RTX 4050).
4. `is_vlm_sane`: Rejects VLM outputs containing conversational commentary, `<think>`
   leakage, repetition loops, counting loops, non-Arabic hallucinations, or extreme
   length anomalies before falling back safely.
"""
from __future__ import annotations

import re
import statistics
import unicodedata
from typing import Any

import cv2
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein as Lev


# Canonical relative order among Arabic combining marks on a single base letter:
# Shadda (0x0651) comes BEFORE vowel harakat (Fatha/Damma/Kasra/Tanwin/Superscript Alef),
# matching standard Unicode NFC & Arabic OpenType shaping (e.g. اللَّه = ل + ّ + َ).
_SHADDA = "\u0651"
_PRIMARY_VOWELS = frozenset({
    "\u064B",  # Fathatan
    "\u064C",  # Dammatan
    "\u064D",  # Kasratan
    "\u064E",  # Fatha
    "\u064F",  # Damma
    "\u0650",  # Kasra
    "\u0652",  # Sukun
    "\u0670",  # Superscript Alef (dagger alef)
})
_HAMZA_COMBINING = frozenset({"\u0653", "\u0654", "\u0655"})  # Madda above, Hamza above, Hamza below

# Preambles / commentary markers strictly forbidden in verbatim OCR output
_COMMENTARY_PATTERNS = re.compile(
    r"^(?:\s*(?:here\s+is|the\s+arabic\s+text|transcription\s*:|sure[,!]|certainly[,!]|"
    r"النص\s+الموجود\s+في\s+الصورة|النص\s+المستخرج\s*:|إليك\s+النص|بالتأكيد|"
    r"<think>|</think>))",
    re.IGNORECASE,
)

# Valid short standalone Arabic structural headings / numerals that must NEVER be mistaken for ornaments
_VALID_SHORT_TOKENS = frozenset({
    "باب", "فصل", "كتاب", "تمهيد", "مقدمة", "خاتمة", "تنبيه", "فائدة", "مسألة",
    "فرع", "مطلب", "مبحث", "خاتمه", "مقدمه", "فهرس", "المتن", "الشرح", "حاشية",
})


def _mark_sort_key(ch: str) -> int:
    if ch in _HAMZA_COMBINING:
        return 0
    if ch == _SHADDA:
        return 1
    if ch in ("\u064E", "\u064F", "\u0650", "\u0652", "\u064B", "\u064C", "\u064D"):
        return 2
    if ch == "\u0670":
        return 3
    return 4 + unicodedata.combining(ch)


def canonicalize_arabic_marks(text: str) -> str:
    """Canonicalize Arabic combining marks (NFC + duplicate-identical-mark deduplication) safely.

    Guarantees:
    - ZERO modification of base letters (`ي/ى`, `ة/ه`, `ا/أ/إ/ٱ`, `ک/ك` untouched).
    - ZERO modification of sacred symbols (`ﷺ`, `ﷻ`, `﷽`, `﴿`, `﴾`).
    - Removes ONLY physically impossible consecutive duplicate combining marks on the
      exact same base character (e.g. `\u064E\u064E` -> `\u064E`, `\u0651\u0651` -> `\u0651`).
    - Orders Shadda + Vowel consistently (`ّ` then `َ/ُ/ِ/ً/ٌ/ٍ/ٰ`) and composes standard
      base+hamza sequences (`ا + ٔ -> أ`, `ا + ٕ -> إ`, `ا + ٓ -> آ`) via selective NFC.
    """
    if not text:
        return ""

    out: list[str] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        # Pass non-combining character, then collect any immediately attached combining cluster
        if unicodedata.combining(ch) == 0:
            j = i + 1
            cluster_marks: list[str] = []
            while j < n and unicodedata.combining(text[j]) > 0:
                cluster_marks.append(text[j])
                j += 1

            if not cluster_marks:
                out.append(ch)
            else:
                # Deduplicate identical combining marks on the same base char while preserving order
                deduped: list[str] = []
                seen_marks: set[str] = set()
                for m in cluster_marks:
                    if m not in seen_marks:
                        seen_marks.add(m)
                        deduped.append(m)
                deduped.sort(key=_mark_sort_key)

                # Compose ONLY standard Alef/Waw/Ya + combining hamza/madda safely via NFC
                # (Never run NFC on Presentation Forms like ﷺ or ﷽)
                code = ord(ch)
                if 0x0621 <= code <= 0x064A:
                    composed = unicodedata.normalize("NFC", ch + "".join(deduped))
                    out.append(composed)
                else:
                    out.append(ch + "".join(deduped))
            i = j
        else:
            # Orphan combining mark at start of string/line: keep single copy if not duplicate of previous
            if not out or not out[-1].endswith(ch):
                out.append(ch)
            i += 1

    return "".join(out)


def detect_ghost_ornaments(
    crop_gray: np.ndarray,
    waraqa_text: str,
    waraqa_conf_pct: float,
    box_pixels: list[int] | tuple[int, int, int, int],
    page_shape: tuple[int, int],
) -> tuple[bool, str]:
    """Identify phantom CTC lines produced by decorative borders, floral dividers, or arabesque rules.

    Requires BOTH visual ornament geometry AND degenerate/low-confidence CTC text so real
    short headings (`باب`, `فصل`, page numbers) are NEVER dropped.
    """
    txt = (waraqa_text or "").strip()
    if not txt:
        return True, "empty_box"

    # Never drop high-confidence text, multi-word high-confidence sentences, or valid page numbers / short headings
    stripped_marks = "".join(c for c in txt if not unicodedata.combining(c)).strip()
    clean_alnum = "".join(c for c in stripped_marks if c.isalnum())
    if waraqa_conf_pct >= 88.5 and len(clean_alnum) >= 2:
        return False, ""
    if stripped_marks in _VALID_SHORT_TOKENS or (clean_alnum.isdigit() and len(clean_alnum) <= 4 and waraqa_conf_pct >= 72.0):
        return False, ""

    page_h, page_w = page_shape
    x0, y0, x1, y1 = (int(v) for v in box_pixels)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)

    # Check CTC text degeneracy (typical of ornaments read by CTC: "م م م", "ه ـ ه", single repeated chars, symbols)
    arabic_letters = [c for c in stripped_marks if "\u0621" <= c <= "\u064A"]
    tokens = stripped_marks.split()
    single_char_ratio = sum(1 for t in tokens if len(t) <= 1) / max(1, len(tokens))
    unique_letters = len(set(arabic_letters))

    ctc_degenerate = (
        len(arabic_letters) == 0
        or (waraqa_conf_pct < 74.0 and len(arabic_letters) <= 3)
        or (waraqa_conf_pct < 84.0 and len(arabic_letters) >= 3 and unique_letters <= 2)
        or (waraqa_conf_pct < 83.0 and len(tokens) >= 3 and single_char_ratio >= 0.66)
    )
    if not ctc_degenerate:
        return False, ""

    # Visual ornament geometry checks on `crop_gray`
    if crop_gray is None or crop_gray.size < 32:
        return (waraqa_conf_pct < 60.0 and len(arabic_letters) <= 1), "tiny_low_conf"

    # 1. Ultra-thin horizontal rule / divider strip (`bh < 1.1% page_h` and wide aspect `bw / bh >= 14`)
    if bh <= max(14, int(page_h * 0.011)) and (bw / bh) >= 14.0:
        return True, "ornamental_divider_rule"

    # 2. Outer margin frame border artifact (hugging top/bottom/left/right 3% edge with very low CTC conf)
    near_outer_edge = (y1 <= int(page_h * 0.035)) or (y0 >= int(page_h * 0.965)) or (x1 <= int(page_w * 0.04)) or (x0 >= int(page_w * 0.96))
    if near_outer_edge and waraqa_conf_pct < 76.0:
        return True, "margin_frame_ornament"

    # 3. Centered symmetric floral / arabesque chapter ornament:
    # Ornaments exhibit high left-right mirror symmetry in horizontal ink density profile compared to Arabic words!
    _, bin_crop = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if int(bin_crop.sum()) > 0 and bw >= 40:
        col_profile = bin_crop.mean(axis=0).astype(np.float32)
        # Smooth to 32 bins to measure macro left-right floral symmetry
        bins = cv2.resize(col_profile.reshape(1, -1), (32, 1), interpolation=cv2.INTER_AREA).ravel()
        norm = float(np.linalg.norm(bins))
        if norm > 1e-3:
            mirror_sim = float(np.dot(bins, bins[::-1]) / (norm * norm))
            centered = abs(((x0 + x1) / 2.0) - (page_w / 2.0)) <= page_w * 0.14
            if mirror_sim >= 0.91 and centered and waraqa_conf_pct < 84.0:
                return True, "symmetric_floral_ornament"

    if waraqa_conf_pct < 52.0 and len(arabic_letters) <= 2:
        return True, "extreme_low_conf_noise"

    return False, ""


def mark_side_notes(lines, width, height):
    """Require a separate narrow column, repeated alignment and smaller type."""
    eligible = [ln for ln in lines if ln.get("role") in ("body", "page")
                and 0.10 * height < ln["pixels"][1] < 0.88 * height]
    body = [ln["pixels"] for ln in eligible if ln["pixels"][2] - ln["pixels"][0] >= width * 0.48]
    if len(body) < 5:
        return 0
    size = statistics.median(b - y for x, y, r, b in body)
    count = 0
    for right in (True, False):
        # Use outermost body edges to avoid treating indented verse as marginalia.
        edge = max(b[2] for b in body) if right else min(b[0] for b in body)
        candidates = []
        for line in eligible:
            x, y, r, b = line["pixels"]
            gap = x - edge if right else edge - r
            if gap < 0.018 * width or r - x > 0.20 * width or b - y > 0.85 * size:
                continue
            if any(top < b and bottom > y for _, top, _, bottom in body):
                candidates.append(line)
        if len(candidates) >= 2:
            for line in candidates:
                line.update(role="margin", needs_review=True)
            count += len(candidates)
    return count


def compare_cpu_line(line, candidate, confidence):
    """Use independent OCR only to repair visibly broken lines. Preserve all printed marks."""
    text = canonicalize_arabic_marks(candidate.strip())
    old = line["text"]
    if not text or "\ufffd" in text or "\n" in text or not re.search("[ء-ي]", text):
        return
    if text == old:
        line["cpu_agreement"] = True
        return
    line["needs_review"] = True
    line["cpu_alternative"] = text
    broken = not old.strip() or "\ufffd" in old
    if (broken and confidence >= 88 and confidence > line["confidence"] + 8
            and not any(unicodedata.combining(c) for c in old)
            and (not old.strip() or Lev.normalized_distance(text, old) <= 0.25)):
        line.update(ocr_first=old, text=text, decision="tesseract-line", confidence=confidence)


def classify_page_complexity(
    *,
    mode: str,
    waraqa_lines: list[dict[str, Any]],
    page_shape: tuple[int, int],
    illumination_flattened: bool = False,
    two_columns: bool = False,
) -> dict[str, Any]:
    """Decide whether a page uses pure Waraqa ONNX, Selective Line VLM rescue, or Full-Page Nuqta-4B VLM.

    Modes:
    - `cpu_fast` / `fast`: bounded CPU line checks without VLM.
    - `vlm_max`: strictly `vlm_full_page` (`Nuqta-4B VLM` for every non-digital page).
    - `smart_hybrid` / `auto` / `heritage` / `ocr`: adaptive visual & confidence arbitration!
    """
    if mode in ("cpu_fast", "fast"):
        weak = [i for i, line in enumerate(waraqa_lines)
                if not line.get("text", "").strip() or "\ufffd" in line["text"]
                or float(line.get("confidence") or 0) < 72]
        weak.sort(key=lambda i: float(waraqa_lines[i].get("confidence") or 0))
        return {
            "decision": "cpu_line_check" if weak else "waraqa_only",
            "reasons": ["cpu_fast_mode"],
            "rescue_line_indices": weak[:3],
        }

    if mode == "vlm_max":
        return {
            "decision": "vlm_full_page",
            "reasons": ["vlm_max_mode_forced"],
            "rescue_line_indices": [],
        }

    if not waraqa_lines or not any((x.get("text") or "").strip() for x in waraqa_lines):
        return {
            "decision": "vlm_full_page",
            "reasons": ["no_waraqa_lines_detected"],
            "rescue_line_indices": [],
        }

    confs = [float(ln.get("confidence", 0.0) or 0.0) for ln in waraqa_lines]
    heights = [
        max(1, int(ln["pixels"][3]) - int(ln["pixels"][1]))
        for ln in waraqa_lines
        if ln.get("pixels") and len(ln["pixels"]) == 4
    ]
    med_h = statistics.median(heights) if heights else 32.0
    max_h = max(heights) if heights else 32.0
    mean_conf = statistics.mean(confs) if confs else 0.0
    min_conf = min(confs) if confs else 0.0

    all_text = "\n".join(ln.get("text", "") for ln in waraqa_lines if ln.get("text"))
    mark_count = sum(1 for c in all_text if unicodedata.combining(c) > 0)
    base_letters = max(1, sum(1 for c in all_text if "\u0621" <= c <= "\u064A"))
    mark_density = mark_count / base_letters

    # Identify individual lines needing Nuqta-4B VLM rescue (< 90% confidence, calligraphic tall lines, odd chars, or multiscale divergence)
    rescue_indices: list[int] = []
    reasons: list[str] = []

    for idx, ln in enumerate(waraqa_lines):
        c = float(ln.get("confidence", 0.0) or 0.0)
        txt = ln.get("text") or ""
        px = ln.get("pixels") or [0, 0, 10, 10]
        lh = max(1, int(px[3]) - int(px[1]))
        role = ln.get("role", "page")

        # Check multiscale fx=1.25 disagreement if recorded
        fx_div = 0.0
        if "ocr_first" in ln and ln["ocr_first"] and txt:
            fx_div = Lev.normalized_distance(ln["ocr_first"], txt)
        elif "retry125" in ln and ln["retry125"] and txt:
            fx_div = Lev.normalized_distance(ln["retry125"], txt)

        is_tall_calligraphy = (len(waraqa_lines) >= 4) and (lh >= med_h * 1.62) and (c < 95.5)
        has_corrupt = ("\ufffd" in txt) or bool(ln.get("odd_chars"))
        low_conf = c < 90.0
        unstable_header = (role == "header") and (c < 93.0) and len(txt.strip()) >= 4

        # Skip marginal calls only with exact agreement including diacritics.
        # Keep low confidence flags for the human review queue.
        if (mode in ("smart_hybrid", "auto") and mean_conf >= 93.5 and
                len(waraqa_lines) >= 10 and role in ("page", "body") and
                not two_columns and mark_density < 0.24 and not is_tall_calligraphy and
                not has_corrupt and len(txt.strip()) >= 12 and 88.0 <= c < 90.0 and
                ln.get("retry125") == txt and float(ln.get("retry125_conf") or 0) >= 89.0):
            continue
        if not txt.strip() or low_conf or is_tall_calligraphy or has_corrupt or (fx_div > 0.14 and c < 94.0) or unstable_header:
            rescue_indices.append(idx)

    # Full-page VLM conditions:
    # 1. Cover / decorative title page (<= 5 lines with low confidence or huge calligraphic height ratio)
    if len(waraqa_lines) <= 5 and (min_conf < 89.0 or (max_h / max(1.0, med_h)) >= 2.1):
        reasons.append("decorative_title_or_cover_page")
        return {"decision": "vlm_full_page", "reasons": reasons, "rescue_line_indices": rescue_indices}

    # 2. Widespread complex script / Thuluth / Ruq'ah / Diwani / degraded scan (many lines < 90% or mean < 90.5%)
    low_ratio = len(rescue_indices) / max(1, len(waraqa_lines))
    if mean_conf < 90.5 or low_ratio >= 0.28 or len(rescue_indices) >= 6:
        reasons.append(f"high_complexity_or_low_waraqa_conf(mean={mean_conf:.1f}%,low_lines={len(rescue_indices)})")
        return {"decision": "vlm_full_page", "reasons": reasons, "rescue_line_indices": rescue_indices}

    # 3. Heavily vocalized heritage page where CTC mark confidence is suboptimal (or `heritage` mode with dense marks)
    if mark_density >= 0.24 and (mean_conf < 93.5 or mode == "heritage"):
        reasons.append(f"dense_tashkeel_heritage(density={mark_density:.2f},mean={mean_conf:.1f}%)")
        return {"decision": "vlm_full_page", "reasons": reasons, "rescue_line_indices": rescue_indices}

    # 4. Degraded / yellowed scan with uneven lighting and uncertain lines
    if illumination_flattened and mean_conf < 92.0 and len(rescue_indices) >= 2:
        reasons.append("degraded_illumination_scan")
        return {"decision": "vlm_full_page", "reasons": reasons, "rescue_line_indices": rescue_indices}

    # 5. Two-column layout with low confidence
    if two_columns and mean_conf < 92.5:
        reasons.append("two_column_complex_layout")
        return {"decision": "vlm_full_page", "reasons": reasons, "rescue_line_indices": rescue_indices}

    # 6. Selective line-level VLM rescue (1..5 specific low-confidence or calligraphic lines on an otherwise clean page!)
    if rescue_indices:
        reasons.append(f"selective_vlm_line_rescue({len(rescue_indices)}_lines)")
        return {"decision": "vlm_selective_lines", "reasons": reasons, "rescue_line_indices": rescue_indices}

    return {
        "decision": "waraqa_only",
        "reasons": [f"high_confidence_waraqa(mean={mean_conf:.1f}%)"],
        "rescue_line_indices": [],
    }


def is_vlm_sane(
    vlm_text: str,
    crop_image: Image.Image,
    *,
    reference_ocr_text: str = "",
    is_line_crop: bool = False,
) -> tuple[bool, str]:
    """Strict Zero-Hallucination Guard for VLM output."""
    from nuqta.ocr import has_ink
    from nuqta.text import counting_sequence, looped

    txt = (vlm_text or "").strip()
    if not txt:
        if has_ink(crop_image):
            return False, "empty_output_on_ink_image"
        return True, "blank_ok"

    # 1. Reject conversational commentary / prompt leakage / unstripped <think>
    if _COMMENTARY_PATTERNS.search(txt) or "<think>" in txt or "</think>" in txt:
        return False, "commentary_or_think_preamble"

    # 2. Reject repetition loops & ascending number-counting loops
    if looped(txt):
        return False, "repetition_loop_detected"
    if counting_sequence(txt, min_run=18 if is_line_crop else 35):
        return False, "counting_sequence_hallucination"

    # 3. Single-character runaway dominance check
    letters = [c for c in txt if c.isalpha()]
    if len(letters) >= 35:
        most_common = max(set(letters), key=letters.count)
        if letters.count(most_common) / len(letters) > 0.48:
            return False, "single_character_dominance"

    # 4. Unexpected foreign-script hallucination (e.g. CJK / Cyrillic when reading Arabic heritage text)
    cjk_cyrillic = sum(
        1 for c in txt
        if (0x4E00 <= ord(c) <= 0x9FFF) or (0x0400 <= ord(c) <= 0x04FF)
    )
    if cjk_cyrillic >= 3:
        return False, "foreign_script_hallucination"

    # 5. Length sanity check against non-degenerate reference OCR when available
    ref_clean = "".join(c for c in (reference_ocr_text or "") if not unicodedata.combining(c)).strip()
    vlm_clean = "".join(c for c in txt if not unicodedata.combining(c)).strip()
    if len(ref_clean) >= (18 if is_line_crop else 80):
        ratio = len(vlm_clean) / max(1, len(ref_clean))
        if ratio < 0.22:
            return False, f"abnormally_short_vs_ref({ratio:.2f})"
        if ratio > 3.60:
            return False, f"abnormally_long_vs_ref({ratio:.2f})"

    return True, "ok"
