"""Tier 0: Digital-Born Arabic PDF Intelligence Bridge (misraj-ai/qalam + Fallback).

Inspects each PDF page individually (supporting true hybrid digital + scanned PDFs)
before any OCR engine is invoked:
- Uses `qalam` (Rust + Python) with a thread-safe bounded 2-document LRU cache so
  multi-hundred-page books are parsed once in Rust without O(N^2) re-parsing or RAM leaks.
- Decomposes Arabic Presentation Forms (U+FB50..U+FDFF, U+FE70..U+FEFF) and Lam-Alef
  ligatures cleanly without detaching spacing presentation harakat (U+FE70..U+FE7F)
  and while preserving sacred heritage symbols (ﷺ, ﷻ, ﷽, ﴿, ﴾) and exact orthography.
- Rejects corrupted font maps, PUA glyphs, Mojibake, reversed visual-order text,
  or scanned pages carrying only a short digital header/watermark.
- Separates digital `body` vs `notes` (footnotes) using `qalam` line geometry
  (type size, baseline step, and footnote numbering/rule markers).
- Falls back safely to `PyMuPDF` / `pypdfium2` if a non-standard PDF triggers `QalamError`.
"""
from __future__ import annotations

import collections
import ctypes
import os
import re
import statistics
import threading
import unicodedata
from pathlib import Path
from typing import Any

_CACHE_LOCK = threading.RLock()
_MAX_CACHED_DOCS = 2
_DOC_CACHE: "collections.OrderedDict[tuple[str, int, int], Any]" = collections.OrderedDict()

# Sacred / structural codepoints in Presentation Forms-A that must NOT be NFKC-flattened
# into awkward multi-word expansions (except ﷲ U+FDF2 -> الله for clean searchability).
_PRESERVE_SACRED = frozenset({
    "\uFDFA",  # ﷺ
    "\uFDFB",  # ﷻ
    "\uFDFD",  # ﷽
    "\uFD3E",  # ﴿
    "\uFD3F",  # ﴾
})

# Spacing Presentation Forms for Arabic Harakat (U+FE70..U+FE7F):
# Naive NFKC turns U+FE76 into " \u064E" (a space + fatha!), detaching the harakah from its letter!
_SPACING_HARAKAT_MAP = {
    "\uFE70": "\u064B",  # Fathatan isolated
    "\uFE71": "\u064B",  # Tatweel + Fathatan -> attach Fathatan
    "\uFE72": "\u064C",  # Dammatan isolated
    "\uFE74": "\u064D",  # Kasratan isolated
    "\uFE76": "\u064E",  # Fatha isolated
    "\uFE77": "\u064E",  # Fatha medial
    "\uFE78": "\u064F",  # Damma isolated
    "\uFE79": "\u064F",  # Damma medial
    "\uFE7A": "\u0650",  # Kasra isolated
    "\uFE7B": "\u0650",  # Kasra medial
    "\uFE7C": "\u0651",  # Shadda isolated
    "\uFE7D": "\u0651",  # Shadda medial
    "\uFE7E": "\u0652",  # Sukun isolated
    "\uFE7F": "\u0652",  # Sukun medial
}

_FOOT_RULE_RE = re.compile(r"^\s*[_\-ـ─━═]{4,}\s*$")
_FOOT_START_RE = re.compile(
    r"^\s*(?:[\(\[\{«]?\s*[0-9٠-٩۰-۹]{1,3}\s*[\)\]\}\-\.،»]|[\*٭†])(?:\s|$)"
)
_ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A]{3,}")

# Common genuine Arabic words ending in "لا" (unvocalized) so we never false-flag them as reversed "ال"
_VALID_LA_SUFFIX_WORDS = frozenset({
    "إلا", "ألا", "كلا", "لئلا", "هلا", "ولا", "فلا", "بلا", "علا", "غلا", "خلا",
    "تلا", "ملا", "حلا", "جلا", "سلا", "بلى", "على", "إلى", "أولا", "فعلا", "مثلا",
    "أصلا", "فضلا", "قليلا", "طويلا", "جميلا", "سبيلا", "رسولا", "قولا", "عملا",
    "كاملا", "شاملا", "حالا", "مالا", "رجالا", "شمالا", "بدلا", "سهلا", "أهلا",
    "ليلا", "نهارا", "تفصيلا", "إجمالا", "استدلالا", "احتمالا", "انتقالا",
})


def get_short_path_if_needed(path: Path | str) -> str:
    """Return Win32 8.3 short path when available if path contains non-ASCII characters."""
    s = str(path)
    if os.name != "nt" or s.isascii():
        return s
    try:
        buf = ctypes.create_unicode_buffer(1024)
        res = ctypes.windll.kernel32.GetShortPathNameW(s, buf, 1024)
        if 0 < res < 1024 and buf.value:
            return buf.value
    except Exception:
        pass
    return s


def clear_cache() -> None:
    """Release all cached Qalam Document instances immediately to free RAM."""
    with _CACHE_LOCK:
        _DOC_CACHE.clear()


def evict_document(path: Path | str) -> None:
    """Evict a specific PDF from the bounded Qalam document cache."""
    abs_p = os.path.abspath(str(path))
    with _CACHE_LOCK:
        for k in [key for key in _DOC_CACHE if key[0] == abs_p]:
            _DOC_CACHE.pop(k, None)


def _get_qalam_document(path: Path):
    import qalam

    abs_p = os.path.abspath(str(path))
    st = os.stat(abs_p)
    key = (abs_p, int(st.st_size), int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))))

    with _CACHE_LOCK:
        if key in _DOC_CACHE:
            _DOC_CACHE.move_to_end(key)
            return _DOC_CACHE[key]

    # Parse outside lock or inside lock; inside lock prevents duplicate parse across 2 threads!
    with _CACHE_LOCK:
        if key in _DOC_CACHE:
            _DOC_CACHE.move_to_end(key)
            return _DOC_CACHE[key]
        try:
            doc = qalam.Document(abs_p)
        except Exception:
            short_p = get_short_path_if_needed(abs_p)
            if short_p != abs_p:
                doc = qalam.Document(short_p)
            else:
                raise
        _DOC_CACHE[key] = doc
        while len(_DOC_CACHE) > _MAX_CACHED_DOCS:
            _DOC_CACHE.popitem(last=False)
        return doc


def decompose_presentation_forms(text: str) -> str:
    """Decompose Arabic Presentation Forms & Lam-Alef ligatures safely without losing harakat or sacred ligatures."""
    if not text:
        return ""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch in _PRESERVE_SACRED:
            out.append(ch)
        elif ch == "\uFDF2":
            # ﷲ -> الله
            out.append("الله")
        elif ch in _SPACING_HARAKAT_MAP:
            mark = _SPACING_HARAKAT_MAP[ch]
            # If preceded by an unexpected space that separated base letter and spacing mark, drop that space
            if len(out) >= 2 and out[-1] == " " and ("\u0621" <= out[-2] <= "\u064A" or unicodedata.combining(out[-2]) > 0):
                out.pop()
            out.append(mark)
        elif (0xFB50 <= code <= 0xFDFF) or (0xFE70 <= code <= 0xFEFF):
            if code == 0xFEFF:
                continue  # Strip zero-width no-break space / BOM inside text
            decomp = unicodedata.normalize("NFKC", ch)
            # Some isolated forms in NFKC start with a leading space + combining mark
            if len(decomp) >= 2 and decomp[0] == " " and unicodedata.combining(decomp[1]) > 0:
                decomp = decomp[1:]
            out.append(decomp)
        else:
            out.append(ch)

    joined = "".join(out).replace("\u00a0", " ")
    # Apply canonical mark ordering without altering heritage spelling
    try:
        import ocr_arbitrate
        return ocr_arbitrate.canonicalize_arabic_marks(joined)
    except Exception:
        return unicodedata.normalize("NFC", joined)


def _strip_marks(s: str) -> str:
    return "".join(c for c in s if not unicodedata.combining(c))


def check_arabic_text_sanity(text: str) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify extracted digital Arabic text is free of font corruption, PUA glyphs, Mojibake, and visual reversal."""
    reasons: list[str] = []
    if not text or not text.strip():
        return False, ["empty_text"], {"alnum": 0, "arabic_letters": 0}

    alnum = 0
    arabic_letters = 0
    marks = 0
    bad_chars = 0
    cmap_collision_chars = 0

    for c in text:
        cat = unicodedata.category(c)
        cp = ord(c)
        if c == "\ufffd" or cat in ("Co", "Cn", "Cs") or (cat == "Cc" and c not in ("\n", "\r", "\t")):
            bad_chars += 1
        elif (
            (0x0100 <= cp <= 0x052F)  # Latin-Extended / IPA / Greek / Cyrillic font-cmap garbage
            or (0x0E00 <= cp <= 0x137F)  # Thai / Myanmar / Georgian / Ethiopic cmap garbage
        ):
            cmap_collision_chars += 1
        elif c.isalnum():
            alnum += 1
            if "\u0621" <= c <= "\u064A" or "\u066E" <= c <= "\u06D3":
                arabic_letters += 1
        elif unicodedata.combining(c) > 0:
            if 0x0300 <= cp <= 0x0489:  # Non-Arabic combining marks from broken ToUnicode cmaps
                cmap_collision_chars += 1
            else:
                marks += 1

    if cmap_collision_chars > 0:
        bad_chars += cmap_collision_chars
        reasons.append(f"broken_font_tounicode_cmap:{cmap_collision_chars}")

    if "Ø" in text and "Ù" in text:
        bad_chars += sum(text.count(x) for x in ("Ø", "Ù", "Ã", "Â"))
        reasons.append("mojibake_utf8_latin1")

    if bad_chars > 0:
        reasons.append(f"corrupt_or_pua_chars:{bad_chars}")

    # Detect visual-order (reversed) or baseline-shattered Arabic extraction:
    # 1) Disconnected single/2-letter syllables shattered across lines (e.g. Traditional/Simplified Arabic PDF baseline shift)
    raw_tokens = [t.strip(".,،؛:!؟()[]{}«»\"'ـ-﴿﴾") for t in text.split()]
    ar_tokens = [_strip_marks(t) for t in raw_tokens if any("\u0621" <= c <= "\u064A" for c in t)]
    if len(ar_tokens) >= 8:
        single_letter_tokens = sum(1 for t in ar_tokens if len(t) == 1 and "\u0621" <= t <= "\u064A" and t != "و")
        if single_letter_tokens / len(ar_tokens) > 0.16:
            reasons.append("disconnected_single_letters")

        # Catch 1-2 letter syllable shattering ("سْ رَّ حْمَ رَّ") where >= 40% of Arabic tokens are <= 2 base letters
        tiny_syllables = sum(
            1 for t in ar_tokens
            if len(t) <= 2 and t not in ("في", "من", "عن", "مع", "لم", "لن", "لا", "ما", "هو", "هي", "هم", "ثم", "بل", "قد", "أو", "لو", "إن", "أن", "كل", "رب", "له")
        )
        if tiny_syllables / len(ar_tokens) > 0.24:
            reasons.append("shattered_cursive_syllables")

        # 2) Reversed definite article ("...لا" at end of words with zero "ال..." at start)
        al_prefix = sum(1 for t in ar_tokens if len(t) >= 4 and t.startswith("ال"))
        la_suffix = sum(
            1 for t in ar_tokens
            if len(t) >= 4 and t.endswith("لا") and t not in _VALID_LA_SUFFIX_WORDS
        )
        if la_suffix >= 4 and la_suffix > al_prefix * 1.5:
            reasons.append("reversed_visual_bidi_order")

    # 3) Catch floating orphan harakat lines (zero base letters, e.g. "\nَّ\n") or 1-2 letter baseline-dropped fragments ("\nلمُ\n", "\nعِ\n")
    non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for idx_ln, ln_s in enumerate(non_empty_lines):
        has_comb = any(unicodedata.combining(c) > 0 for c in ln_s)
        base_only = _strip_marks(ln_s).strip()
        if has_comb and not any(c.isalnum() for c in base_only):
            reasons.append("orphan_floating_diacritic_line")
            break
        if " " not in ln_s:
            base_ln = base_only.strip(".,،؛:!؟()[]{}«»\"'ـ-﴿﴾*٠١٢٣٤٥٦٧٨٩0123456789")
            if 1 <= len(base_ln) <= 2 and base_ln not in ("ص", "ج", "تم"):
                reasons.append("detached_baseline_orphan_glyphs")
                break

    stats = {
        "length": len(text),
        "alnum": alnum,
        "arabic_letters": arabic_letters,
        "marks": marks,
        "suspect_chars": bad_chars,
    }
    is_ok = (len(reasons) == 0) and (alnum > 0)
    return is_ok, reasons, stats


def _split_qalam_lines_body_foot(qpage: Any, full_text: str) -> tuple[str, str, list[dict[str, Any]]]:
    """Use Qalam's line baselines, font sizes, and footnote markers to separate (body, foot) accurately."""
    try:
        qlines = list(getattr(qpage, "lines", None) or [])
    except Exception:
        qlines = []

    if not qlines:
        lines = [decompose_presentation_forms(ln) for ln in full_text.splitlines()]
        for i in range(max(1, int(len(lines) * 0.30)), len(lines) - 1):
            if _FOOT_RULE_RE.match(lines[i]):
                body = "\n".join(lines[:i]).rstrip()
                foot = "\n".join(lines[i + 1 :]).strip()
                regs = [{"role": "body", "text": body, "confidence": 99.5}]
                if foot:
                    regs.append({"role": "notes", "text": foot, "confidence": 99.5})
                return body, foot, regs
        clean_full = "\n".join(lines)
        return clean_full, "", [{"role": "body", "text": clean_full, "confidence": 99.5}]

    page_h = float(getattr(qpage, "height", 0.0) or 792.0)
    norm_lines: list[dict[str, Any]] = []
    for ln in qlines:
        txt = decompose_presentation_forms(getattr(ln, "text", "") or "").strip()
        if not txt:
            continue
        norm_lines.append({
            "text": txt,
            "size": float(getattr(ln, "size", 12.0) or 12.0),
            "baseline": float(getattr(ln, "baseline", 0.0) or 0.0),  # PDF points from bottom
            "conf": round(float(getattr(ln, "confidence", 1.0) or 1.0) * 100.0, 2),
        })

    if len(norm_lines) < 3:
        joined = "\n".join(x["text"] for x in norm_lines)
        return joined, "", [{"role": "body", "text": ln["text"], "confidence": ln["conf"]} for ln in norm_lines]

    # Compute median body font size from upper 60% of lines
    upper_count = max(2, int(len(norm_lines) * 0.6))
    body_size = statistics.median(x["size"] for x in norm_lines[:upper_count])
    steps = [
        abs(norm_lines[i - 1]["baseline"] - norm_lines[i]["baseline"])
        for i in range(1, len(norm_lines))
        if norm_lines[i - 1]["baseline"] > norm_lines[i]["baseline"]
    ]
    med_step = statistics.median(steps) if steps else 14.0

    split_idx: int | None = None
    rule_line_idx: int | None = None

    for idx in range(1, len(norm_lines)):
        ln = norm_lines[idx]
        txt = ln["text"]
        # In PDF points from bottom, lower half/two-thirds of page has baseline < 0.62 * page_h
        in_lower_zone = (ln["baseline"] <= page_h * 0.65) or (idx >= int(len(norm_lines) * 0.35))
        if not in_lower_zone:
            continue

        if _FOOT_RULE_RE.match(txt):
            if idx + 1 < len(norm_lines):
                rule_line_idx = idx
                split_idx = idx + 1
                break

        # Detect geometric + typographic footnote transition (smaller font + footnote marker + vertical gap)
        if not _FOOT_START_RE.match(txt) or ln["size"] > body_size * 0.91:
            continue
        tail = norm_lines[idx:]
        tail_med_size = statistics.median(x["size"] for x in tail)
        gap_above = norm_lines[idx - 1]["baseline"] - ln["baseline"]
        smaller_type = (body_size > 0) and (tail_med_size <= body_size * 0.90) and (ln["size"] <= body_size * 0.91)
        has_gap = gap_above >= med_step * 1.32
        if smaller_type and (has_gap or tail_med_size <= body_size * 0.85):
            split_idx = idx
            break

    regions: list[dict[str, Any]] = []
    if split_idx is not None and split_idx < len(norm_lines):
        body_end = rule_line_idx if rule_line_idx is not None else split_idx
        body_items = norm_lines[:body_end]
        foot_items = norm_lines[split_idx:]
        for item in body_items:
            regions.append({"role": "body", "text": item["text"], "confidence": item["conf"]})
        for item in foot_items:
            regions.append({"role": "notes", "text": item["text"], "confidence": item["conf"]})
        return (
            "\n".join(x["text"] for x in body_items),
            "\n".join(x["text"] for x in foot_items),
            regions,
        )

    for item in norm_lines:
        regions.append({"role": "body", "text": item["text"], "confidence": item["conf"]})
    return "\n".join(x["text"] for x in norm_lines), "", regions


def probe_page(pdf_path: Path | str, page_no: int) -> dict[str, Any]:
    """Inspect 1-based `page_no` with `qalam` (and safe PyMuPDF/pypdfium2 fallback).

    Returns a dictionary:
      - `usable_digital` (bool): True ONLY when the page has a verified, high-confidence,
        logically ordered Arabic digital text layer that needs ZERO OCR.
      - `needs_ocr` (bool): True when visual preprocessing + OCR/VLM must run.
      - `text` (str): Extracted clean full text (body + foot) if `usable_digital`.
      - `body` (str), `foot` (str), `regions` (list[dict]): Structured regions.
      - `confidence` (float): 0..100 confidence score.
      - `engine` (str): `'qalam'` or `'pymupdf_fallback'`.
      - `reasons` (list[str]): Diagnostic reasons when `needs_ocr=True`.
    """
    p = Path(pdf_path)
    try:
        doc = _get_qalam_document(p)
        if not (1 <= page_no <= len(doc)):
            return {
                "usable_digital": False,
                "needs_ocr": True,
                "text": "",
                "body": "",
                "foot": "",
                "regions": [],
                "confidence": 0.0,
                "engine": "qalam",
                "reasons": ["page_out_of_range"],
            }
        qpage = doc.page(page_no)
        q_needs_ocr = bool(getattr(qpage, "needs_ocr", True))
        q_verdict = str(getattr(qpage, "verdict", "needs_ocr"))
        q_conf = float(getattr(qpage, "confidence", 0.0) or 0.0)
        q_reasons = list(getattr(qpage, "reasons", None) or [])
        q_images = list(getattr(qpage, "images", None) or [])
        has_bg_scan = any(bool(getattr(im, "is_background", False)) for im in q_images)

        raw_qtext = getattr(qpage, "text", "") or ""
        norm_text = decompose_presentation_forms(raw_qtext)
        sane_ok, sanity_reasons, stats = check_arabic_text_sanity(norm_text)

        # Geometric vertical-baseline-split check: if two adjacent lines in Qalam have baseline delta < 0.72 * font_size
        # and one of them is a tiny fragment (< 8 chars), a single cursive word was split across two lines!
        try:
            qlines_chk = list(getattr(qpage, "lines", None) or [])
            for li in range(1, len(qlines_chk)):
                b_prev = float(getattr(qlines_chk[li - 1], "baseline", 0.0) or 0.0)
                b_curr = float(getattr(qlines_chk[li], "baseline", 0.0) or 0.0)
                sz_min = min(
                    float(getattr(qlines_chk[li - 1], "size", 12.0) or 12.0),
                    float(getattr(qlines_chk[li], "size", 12.0) or 12.0),
                )
                t_prev = _strip_marks(getattr(qlines_chk[li - 1], "text", "") or "").strip()
                t_curr = _strip_marks(getattr(qlines_chk[li], "text", "") or "").strip()
                if 0.0 < abs(b_prev - b_curr) < 0.76 * sz_min and min(len(t_prev), len(t_curr)) <= 6:
                    sane_ok = False
                    sanity_reasons.append("vertical_baseline_split_corruption")
                    break
        except Exception:
            pass

        # Guard against scanned pages that only have a tiny digital header/watermark
        if has_bg_scan or (q_images and stats.get("alnum", 0) < 75):
            sane_ok = False
            sanity_reasons.append("background_scan_or_sparse_image_text")

        # Allow 'degraded' verdict ONLY when every Qalam warning is benign presentation-form survival of sacred brackets (﴿ ﴾ ﷺ ﷻ ﷽)
        benign_degraded = False
        if q_verdict == "degraded" and q_reasons:
            only_pres_warning = all("presentation-form" in str(r).lower() for r in q_reasons)
            leftover_pres = [
                c for c in norm_text
                if ((0xFB50 <= ord(c) <= 0xFDFF) or (0xFE70 <= ord(c) <= 0xFEFF)) and c not in _PRESERVE_SACRED
            ]
            benign_degraded = only_pres_warning and (len(leftover_pres) == 0)

        usable = (
            (not q_needs_ocr)
            and (q_verdict == "ok" or benign_degraded)
            and (q_conf >= 0.92)
            and sane_ok
        )

        if usable:
            body, foot, regions = _split_qalam_lines_body_foot(qpage, raw_qtext)
            full_clean = body + ("\n" + ("─" * 16) + "\n" + foot if foot else "")
            return {
                "usable_digital": True,
                "needs_ocr": False,
                "text": full_clean if foot else body,
                "body": body,
                "foot": foot,
                "regions": regions,
                "confidence": round(q_conf * 100.0, 2),
                "engine": "qalam",
                "verdict": q_verdict,
                "reasons": [],
                "stats": stats,
            }

        return {
            "usable_digital": False,
            "needs_ocr": True,
            "text": norm_text if sane_ok else "",
            "body": "",
            "foot": "",
            "regions": [],
            "confidence": round(q_conf * 100.0, 2),
            "engine": "qalam",
            "verdict": q_verdict,
            "reasons": q_reasons + sanity_reasons,
            "stats": stats,
        }

    except Exception as q_exc:
        # Graceful fallback to memory-safe pypdfium2 (avoiding PyMuPDF 1.26.7 get_text segfault on Skia tagged PDFs)
        fb_reasons = [f"qalam_fallback:{type(q_exc).__name__}"]
        try:
            import pypdfium2 as pdfium

            from pdfengine import PDF_LOCK
            with PDF_LOCK, pdfium.PdfDocument(Path(p)) as pdoc:
                ppage = pdoc[page_no - 1]
                tp = ppage.get_textpage()
                try:
                    raw_ftext = tp.get_text_bounded(errors="replace").strip()
                finally:
                    tp.close()
                area = max(1.0, float(ppage.get_width() * ppage.get_height()))
                big_imgs = False
                for obj in ppage.get_objects():
                    if obj.type == 3:
                        try:
                            l, b, r, t = obj.get_bounds()
                            if (r - l) * (t - b) > 0.30 * area:
                                big_imgs = True
                                break
                        except Exception:
                            pass
                ppage.close()

            norm_text = decompose_presentation_forms(raw_ftext)
            sane_ok, sanity_reasons, stats = check_arabic_text_sanity(norm_text)
            if big_imgs:
                sane_ok = False
                sanity_reasons.append("fallback_has_scan_image")

            if sane_ok and stats.get("alnum", 0) >= 40:
                body, foot, regions = _split_qalam_lines_body_foot(None, norm_text)
                return {
                    "usable_digital": True,
                    "needs_ocr": False,
                    "text": body + ("\n" + ("─" * 16) + "\n" + foot if foot else ""),
                    "body": body,
                    "foot": foot,
                    "regions": regions,
                    "confidence": 96.0,
                    "engine": "pdfium_fallback",
                    "verdict": "ok_fallback",
                    "reasons": fb_reasons,
                    "stats": stats,
                }
            return {
                "usable_digital": False,
                "needs_ocr": True,
                "text": "",
                "body": "",
                "foot": "",
                "regions": [],
                "confidence": 0.0,
                "engine": "pdfium_fallback",
                "verdict": "needs_ocr",
                "reasons": fb_reasons + sanity_reasons,
                "stats": stats,
            }
        except Exception as fb_exc:
            return {
                "usable_digital": False,
                "needs_ocr": True,
                "text": "",
                "body": "",
                "foot": "",
                "regions": [],
                "confidence": 0.0,
                "engine": "fallback_error",
                "verdict": "needs_ocr",
                "reasons": fb_reasons + [f"pdfium_err:{type(fb_exc).__name__}"],
                "stats": {},
            }
