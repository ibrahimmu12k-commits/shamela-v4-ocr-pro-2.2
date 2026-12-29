"""Bounded, ordered page preparation and OCR. PDF page numbers are one-based."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math
import os
from pathlib import Path
import threading
import unicodedata

import pypdfium2 as pdf
from PIL import Image, ImageOps

import hybrid
import manuscript_detector
import ocr_tuning

PDF_LOCK = threading.RLock()   # shared also by other PDFium users
_BASE = Path(__file__).resolve().parent
_DATA = _BASE / "tessdata"
if not _DATA.is_dir():
    _DATA = _BASE.parent / "package" / "tessdata"
os.environ.setdefault("OMP_THREAD_LIMIT", "4")
_MAX_PIXELS = 16_500_000
_MAX_SIDE = 9000
_worker = threading.local()


_batch_lock = threading.Lock()
_batch_document = None


def worker_limit(mode: str = "smart_hybrid") -> int:
    """Compute optimal parallel prefetch/extraction workers to keep GPU & CPU saturated safely."""
    return ocr_tuning.compute_optimal_prefetch_workers(mode, ocr_tuning.available_memory_mib())


def _safe_extract(path, n, mode, lang, skip_manuscripts=None):
    ocr_tuning.ensure_worker_thread_performance()
    try:
        import time
        start = time.perf_counter()
        result = extract(path, n, mode, lang, skip_manuscripts=skip_manuscripts)
        result["seconds"] = round(time.perf_counter() - start, 5)
        return result
    except Exception as exc:
        return dict(text="", method="error", flags=["فشل استخراج الصفحة " + str(exc)[:120]])


@contextmanager
def _shared_pdf(path):
    with PDF_LOCK:
        document = pdf.PdfDocument(Path(path))
    try:
        yield document
    finally:
        with PDF_LOCK:
            document.close()


def extract_batch(path, numbers, mode="auto", lang="ara", *, stop=None, skip_manuscripts=None):
    """Process a bounded prefetch window and yield results in page order."""
    import gc
    import qalam_bridge

    global _batch_document

    # OpenCV tuning is process-wide. PDFium is shared under PDF_LOCK only.
    with _batch_lock, _shared_pdf(path) as doc:
        previous = hybrid.cv2.getNumThreads()
        try:
            with PDF_LOCK:
                _batch_document = (os.path.abspath(path), doc)
            yield from _ordered_pages(path, numbers, mode, lang, stop, skip_manuscripts)
        finally:
            with PDF_LOCK:
                _batch_document = None
            hybrid.cv2.setNumThreads(previous)
            qalam_bridge.evict_document(path)
            manuscript_detector.clear_document_context(path)
            gc.collect()


def _ordered_pages(path, numbers, mode, lang, stop, skip_manuscripts):
    import gc

    pending = deque()
    remaining = iter(numbers)
    # OpenCV thread settings are process-wide and cannot change inside parallel regions.
    threads = ocr_tuning.get_config()["gpu_acceleration"].get("opencv_threads_per_worker", 2)
    limit = worker_limit(mode)
    hybrid.cv2.setNumThreads(max(1, min(4, int(threads), ocr_tuning.available_cpus() // limit)))
    processed_count = 0

    with ThreadPoolExecutor(max_workers=limit, thread_name_prefix="ocr-prefetch") as pool:
        try:
            while stop is None or not stop.is_set():
                ocr_tuning.unlock_high_performance_qos()
                cap = min(limit, worker_limit(mode))
                while len(pending) < cap:
                    n = next(remaining, None)
                    if n is None or (stop is not None and stop.is_set()):
                        break
                    pending.append(
                        (n, pool.submit(_safe_extract, path, n, mode, lang, skip_manuscripts))
                    )
                if not pending:
                    break
                n, future = pending.popleft()
                result = future.result()
                if result.get("method") == "error" and not (stop and stop.is_set()):
                    # Retry once before failing the job. Never checkpoint a failed page.
                    result = pool.submit(_safe_extract, path, n, mode, lang, skip_manuscripts).result()
                yield n, result
                processed_count += 1
                if processed_count % 128 == 0:
                    gc.collect()
        finally:
            for _, future in pending:
                future.cancel()
            # Running tasks must finish before evicting their document or mode.
            pool.shutdown(wait=True, cancel_futures=True)


@contextmanager
def _recognizer(ts, model, psm):
    """Keep one engine per thread. Never carry page state across recognitions."""
    key = (str(_DATA), model)
    if getattr(_worker, "key", None) != key:
        if hasattr(_worker, "api"):
            _worker.key = None
            _worker.api.End()
            del _worker.api
        _worker.api = ts.PyTessBaseAPI(path=str(_DATA), lang=model, oem=ts.OEM.LSTM_ONLY, psm=psm)
        _worker.key = key
    api = _worker.api
    try:
        api.SetPageSegMode(psm)
        yield api
        api.Clear()
        api.ClearAdaptiveClassifier()
    except BaseException:
        _worker.key = None
        del _worker.api
        api.End()
        raise


def count(path):
    with PDF_LOCK, pdf.PdfDocument(Path(path)) as document:
        return len(document)


@contextmanager
def _page(path, n):
    with PDF_LOCK:
        shared = _batch_document and _batch_document[0] == os.path.abspath(path)
        document = _batch_document[1] if shared else pdf.PdfDocument(Path(path))
        try:
            if not isinstance(n, int) or not 1 <= n <= len(document):
                raise IndexError("رقم الصفحة خارج حدود الملف")
            page = document[n - 1]
            try:
                yield document, page
            finally:
                page.close()
        finally:
            if not shared:
                document.close()


def _image(page, scale, gray=False):
    w, h = page.get_size()
    if not all(0 < v < 1e7 for v in (w, h, scale)):
        raise ValueError("أبعاد الصفحة أو مقياسها غير صالح")
    scale = min(scale, math.sqrt(_MAX_PIXELS / (w * h)), _MAX_SIDE / max(w, h))
    bmp = page.render(scale=scale, grayscale=gray)
    try:
        return bmp.to_pil().copy(), scale
    finally:
        bmp.close()


def render(path, n, scale=1.5, *, target_width=None):
    """Return an independent PIL image of the original, never the OCR work copy."""
    with _page(path, n) as (_, page):
        if target_width:
            scale = max(scale, 1.5 * target_width / page.get_width())
        return _image(page, scale)[0]


def _layer(text):
    letters = sum(c.isalnum() for c in text)
    bad = sum(
        c == "\ufffd"
        or unicodedata.category(c) in ("Co", "Cn", "Cs")
        or (unicodedata.category(c) == "Cc" and not c.isspace())
        for c in text
    )
    bad += sum(text.count(c) for c in ("Ø", "Ù", "Ã", "Â")) if "Ø" in text and "Ù" in text else 0
    return {
        "length": len(text),
        "alphanumeric": letters,
        "suspect_chars": bad,
        "suspect_ratio": round(bad / max(len(text), 1), 5),
    }


def _coverage(page, tp, stats):
    """Flag large image areas lacking positioned text, even under a long digital header."""
    images = 0
    large = []
    area = math.prod(page.get_size())
    for obj in page.get_objects():
        if obj.type != 3:
            continue
        images += 1
        if stats["alphanumeric"] < 60 or stats["suspect_chars"] or len(large) >= 8:
            continue
        try:
            l, b, r, t = obj.get_bounds()
            if (r - l) * (t - b) >= area * 0.30:
                large.append((l, b, r, t))
        except pdf.PdfiumError:
            pass
    if not large:
        return images, False
    try:
        rect_cnt = tp.count_rects()
        if rect_cnt > 5000:
            return images, False
        boxes = [tp.get_rect(i) for i in range(rect_cnt)]
        for l, b, r, t in large:
            hits = [(y, v) for x, y, u, v in boxes if l < (x + u) / 2 < r and b < (y + v) / 2 < t]
            if not hits or max(v for _, v in hits) - min(y for y, _ in hits) < 0.25 * (t - b):
                return images, True
    except pdf.PdfiumError:
        pass
    return images, False


def _layout(image, deskew):
    """Weak layout cues, not assertions about the edition or the content."""
    im = image.copy()
    im.thumbnail((720, 840))
    w, h = im.size
    hist = im.histogram()
    dark = sum(hist[:100]) > w * h * 0.58
    if dark:
        im = ImageOps.invert(im)
    ink = im.point(lambda v: 255 if v < 190 else 0)
    blank = im.getextrema()[0] >= 244
    gutter = False
    angle = 0
    if min(w, h) > 80 and not blank:
        inner = ink.crop((0, h // 6, w, h * 5 // 6))
        proj = list(inner.resize((w, 1), Image.Resampling.BOX).tobytes())
        middle = proj[int(w * 0.49) : int(w * 0.51)]
        gutter = max(middle) < 5 and min(max(proj[: w // 2]), max(proj[w // 2 :])) > 16
        if deskew:
            def score(ang):
                p = ink.rotate(ang).resize((1, h), Image.Resampling.BOX)
                return sum(v * v for v in p.tobytes())

            base = score(0)
            best, rotation = max((score(a / 2), a / 2) for a in range(-8, 9))
            if best > base * 1.08:
                angle = rotation
    return dict(dark=dark, blank_candidate=blank, central_gutter=gutter, wide=w > h * 1.12, deskew_degrees=angle)


def _box(bounds, size, crop, rotation, correction):
    """Undo deskew, quadrant rotation and crop to locate words on the original preview."""
    w, h = size
    theta = math.radians(correction)
    co, si = math.cos(theta), math.sin(theta)

    def point(x, y):
        x, y = x - w / 2, y - h / 2
        x, y = (x * co - y * si) / w + 0.5, (x * si + y * co) / h + 0.5
        for _ in range(rotation // 90):
            x, y = y, 1 - x
        l, t, r, b = crop
        return [min(1, max(0, round(v, 6))) for v in (l + (r - l) * x, t + (b - t) * y)]

    x, y, bw, bh = bounds
    xs, ys = zip(*(point(a, b) for a in (x, x + bw) for b in (y, y + bh)))
    return [min(xs), min(ys), max(xs), max(ys)]


def _sparse_lines(im):
    mask = im.point(lambda x: 255 if x < 160 else 0)
    w, h = mask.size
    rows = mask.resize((1, h), Image.Resampling.BOX).tobytes()
    spans = []
    for i, v in enumerate(rows):
        if v < 2:
            continue
        if not spans or i - spans[-1][1] > max(4, h // 125):
            spans.append([i, i + 1])
        else:
            spans[-1][1] = i + 1
    if not 1 <= len(spans) <= 9:
        return []
    lines = []
    for a, b in spans:
        if not 12 <= b - a <= h * 0.20:
            return []
        l, _, r, _ = mask.crop((0, a, w, b)).getbbox()
        if r - l < 1.5 * (b - a):
            return []
        proj = mask.crop((l, a, r, b)).resize((r - l, 1), Image.Resampling.BOX).tobytes()
        if bytes(max(12, (r - l) // 9)) in proj:
            return []
        pad = max(2, min(h // 250, (b - a) // 8))
        lines.append((max(l - pad, 0), max(a - pad, 0), min(w, r + pad), min(h, b + pad)))
    return lines


def _line_crop(im):
    w, h = im.size
    if h < 12 or w < h * 10:
        return False
    rows = im.point(lambda v: 255 if v < 160 else 0).resize((1, h), Image.Resampling.BOX)
    active = bytes(int(v >= 2) for v in rows.tobytes()).strip(b"\x00")
    return len(active) >= h * 0.35 and bytes(max(5, h // 10)) not in active


def recognize_cpu_line(image, dpi):
    """Recheck a few uncertain lines without loading another page-sized buffer."""
    import tesserocr as ts

    lang = "ara_best" if (_DATA / "ara_best.traineddata").exists() else "ara"
    with _recognizer(ts, lang, ts.PSM.SINGLE_LINE) as api:
        api.SetImage(image)
        api.SetSourceResolution(max(70, round(dpi)))
        if not api.Recognize():
            raise RuntimeError("Tesseract failed")
        return api.GetUTF8Text().strip(), float(api.MeanTextConf())


def _run(im, model, dpi, crop, rotation, angle, psm):
    import tesserocr as ts

    parts = model.split("+")
    if not all(p in ("ara", "ara_best", "fas", "eng") and (_DATA / (p + ".traineddata")).is_file() for p in parts):
        raise ValueError("ملف لغة التعرف غير متاح")
    with _recognizer(ts, model, psm) as api:
        def read(image, x=0, y=0, idx=0):
            api.SetImage(image)
            api.SetSourceResolution(max(70, round(dpi)))
            if not api.Recognize():
                raise RuntimeError("تعذّر التعرف على الصفحة")
            text = api.GetUTF8Text()
            words = []
            for row in api.GetTSVText(0).splitlines():
                cols = row.split("\t", 11)
                if len(cols) != 12 or cols[0] != "5" or not cols[11].strip():
                    continue
                l, t, w, h = map(int, cols[6:10])
                words.append(
                    dict(
                        text=cols[11],
                        confidence=round(float(cols[10]), 2),
                        box=_box((l + x, t + y, w, h), im.size, crop, rotation, angle),
                        line=str(idx) if idx else ".".join(cols[2:5]),
                    )
                )
            return text, words

        text, words = read(im)
        conf = float(api.MeanTextConf()) if words else None
        result = dict(text=text, model=model, method="ocr", confidence=conf, words=words)
        if len(words) < 60:
            lines = _sparse_lines(im)
            if len(lines) > len({w["line"] for w in words}):
                api.SetPageSegMode(ts.PSM.RAW_LINE)
                retries = [read(im.crop(rect), *rect[:2], idx) for idx, rect in enumerate(lines, 1)]
                if not rotation and not angle and tuple(crop) == (0, 0, 1, 1):
                    groups = {}
                    for word in words:
                        groups.setdefault(word["line"], []).append(word)
                    original = [s for s in text.splitlines() if s.strip()]
                    slots = []
                    for group in groups.values():
                        mid = sum((v["box"][1] + v["box"][3]) / 2 for v in group) * im.height / len(group)
                        slots.append(next((i for i, (_, a, _, b) in enumerate(lines) if a <= mid < b), -1))
                    if len(original) == len(slots) and -1 not in slots and slots == sorted(set(slots)):
                        for slot, s, group in zip(slots, original, groups.values()):
                            retries[slot] = (s, group)
                wds = [w for _, ws in retries for w in ws]
                if len(wds) > len(words) and all(ws for _, ws in retries):
                    result.update(
                        text="\n".join(s.rstrip("\n") for s, _ in retries),
                        words=wds,
                        confidence=round(sum(w["confidence"] for w in wds) / len(wds), 2),
                        initial_text=text,
                        layout_retry=True,
                    )
    return result


def extract(path, n, mode="auto", lang="ara", *, crop=None, rotation=0, skip_manuscripts=None):
    if ocr_tuning.cpu_only(mode) and mode in ("auto", "smart_hybrid", "vlm_max"):
        mode = "cpu_fast"
    token = ocr_tuning.active_mode.set(mode)
    try:
        return _extract_page(path, n, mode, lang, crop, rotation, skip_manuscripts)
    finally:
        ocr_tuning.active_mode.reset(token)


def _extract_page(path, n, mode, lang, crop, rotation, skip_manuscripts):
    """Extract one page with Tier 0 Qalam, Tier 1.5 Manuscript Facsimile Guard, and 5-Tier OCR/VLM."""
    valid_modes = ("auto", "smart_hybrid", "vlm_max", "cpu_fast", "fast", "ocr", "compare", "heritage")
    if mode not in valid_modes or rotation not in (0, 90, 180, 270):
        raise ValueError("وضع التحويل أو زاوية الدوران غير صالح")
    force = mode in ("ocr", "compare", "heritage", "vlm_max") or crop is not None or rotation
    crop = (0, 0, 1, 1) if crop is None else tuple(crop)
    if len(crop) != 4 or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1):
        raise ValueError("حدود المنطقة خارج الصفحة")
    flags = []

    digital_rejected = False
    # Tier 0: Qalam Digital-Born Arabic PDF Intelligence (for non-forced modes on full unrotated pages)
    if not force and lang == "ara" and crop == (0, 0, 1, 1) and rotation == 0 and os.getenv("RUBAIE_LEGACY_OCR") != "1":
        try:
            import qalam_bridge
            # Qalam 0.1.3 eagerly decodes every page on open. For large inputs
            # stay page-local, especially after resume or on memory-limited PCs.
            with _page(path, n) as (document, page):
                page_local = len(document) > 256 or os.path.getsize(path) > 96 * 1024 * 1024
                lbl = document.get_page_label(n - 1)
                prot = page.get_rotation()
            qres = (qalam_bridge.probe_pdfium(path, n) if page_local
                    else qalam_bridge.probe_page(path, n))
            reasons = qres.get("reasons") or []
            digital_rejected = bool(qres.get("needs_ocr") and any(
                r != "empty_text" and not r.startswith("qalam_") for r in reasons if isinstance(r, str)
            ))
            fallback = qres.get("engine") == "pdfium_fallback"
            if qres.get("usable_digital"):
                manuscript_detector.record_if_section_divider(path, n, qres["text"])
                return dict(
                    pdf_page=n,
                    pdf_label=lbl,
                    layer_quality=qres.get("stats") or {},
                    images=0,
                    flags=qres.get("reasons", []),
                    rotation=0,
                    pdf_rotation=prot,
                    page_type="digital",
                    uncovered_image=False,
                    crop=[0, 0, 1, 1],
                    dpi=72,
                    alternatives=[],
                    reviewed=False,
                    text=qres["text"],
                    regions=qres.get("regions") or [],
                    method="pdf" if fallback else "qalam",
                    engine_tier="pdf" if fallback else "qalam",
                    model="PDFium" if fallback else "Qalam 0.1.3 (Digital Arabic RTL)",
                    provider="PDFium CPU" if fallback else "Qalam Rust CPU",
                    confidence=qres.get("confidence", 99.5),
                    words=[],
                )
        except Exception as qexc:
            flags.append("فحص Qalam احتياطي • " + type(qexc).__name__)

    with _page(path, n) as (document, page):
        tp = page.get_textpage()
        try:
            if tp.count_chars() > 2_000_000:
                raise ValueError("طبقة النص أكبر من حد المعالجة الآمن للصفحة")
            layer = tp.get_text_bounded(errors="replace")
            stats = _layer(layer)
            images, uncovered = _coverage(page, tp, stats)
        finally:
            tp.close()
        suspect = False
        try:
            layer, suspect = hybrid.probe(path, n, layer, stats)
            stats.update(_layer(layer))
        except Exception as e:
            flags.append("تعذر فحص PyMuPDF " + str(e)[:80])
            suspect = bool(images)
        if digital_rejected and layer.strip():
            suspect = True
            stats["digital_rejected"] = True
        if suspect:
            flags.append("طبقة تحتاج مطابقة مع الصورة")
        category = (
            "suspect"
            if suspect or stats["suspect_chars"]
            else "mixed"
            if images and layer.strip()
            else "digital"
            if stats["alphanumeric"]
            else "scan"
            if images
            else "unresolved"
        )
        if stats["suspect_chars"]:
            flags.append("رموز مشتبهة في طبقة النص")
        if any(a in layer and b in layer for a, b in (("ی", "ي"), ("ک", "ك"))):
            flags.append("اختلاف رموز عربية وفارسية في الطبقة، لم تُوحّد الحروف")
        if images and layer.strip():
            flags.append("صورة وطبقة نص، راجع الترتيب والتغطية")
        if uncovered:
            flags.append("صورة كبيرة بلا تغطية نصية كافية، راجع القراءة البديلة")
        usable = stats["alphanumeric"] > 0 and not stats["suspect_chars"] and (not images or stats["alphanumeric"] >= 60)
        use_ocr = force or not usable or uncovered or suspect
        dpi = (
            (300 if mode in ("fast", "cpu_fast") else 480 if mode in ("heritage", "vlm_max") or 0 < stats.get("scan_dpi", 0) < 180 else 350)
            if use_ocr
            else 84
        )
        route = (
            use_ocr
            and lang == "ara"
            and mode in ("auto", "smart_hybrid", "vlm_max", "cpu_fast", "heritage", "ocr")
            and crop == (0, 0, 1, 1)
            and not rotation
            and os.getenv("RUBAIE_LEGACY_OCR") != "1"
        )
        if route or not use_ocr:
            scale = dpi / 72 if route else 1
        else:
            im, scale = _image(page, dpi / 72, True)
        info = dict(
            pdf_page=n,
            pdf_label=document.get_page_label(n - 1),
            layer_quality=stats,
            images=images,
            flags=flags,
            rotation=rotation,
            pdf_rotation=page.get_rotation(),
            page_type=category,
            uncovered_image=uncovered,
            crop=list(crop),
            dpi=round(scale * 72, 2),
            alternatives=[],
            reviewed=False,
        )

    if not use_ocr:
        import qalam_bridge
        text = qalam_bridge.decompose_presentation_forms(layer) if lang == "ara" else layer
        manuscript_detector.record_if_section_divider(path, n, text)
        return dict(**info, text=text, method="pdf", engine_tier="pdf", provider="PDF CPU",
                    confidence=None, words=[])

    if route:
        try:
            import copy
            import turath
            return turath.extract(path, n, copy.deepcopy(info), layer, mode, skip_manuscripts=skip_manuscripts)
        except Exception as e:
            flags.append("مسار احتياطي • " + type(e).__name__ + " " + str(e)[:80])
            with _page(path, n) as (_, page):
                im, scale = _image(page, dpi / 72, True)
            info["dpi"] = round(scale * 72, 2)
            info["fallback"] = True

    rect = tuple(round(v * dim) for v, dim in zip(crop, im.size * 2))
    if rect[0] >= rect[2] or rect[1] >= rect[3]:
        raise ValueError("المنطقة المحددة صغيرة جدًا")
    if crop != (0, 0, 1, 1):
        im = im.crop(rect)
    if rotation:
        im = im.rotate(-rotation, expand=True)
    layout = info["layout"] = _layout(im, use_ocr and mode in ("auto", "heritage"))
    if layout["wide"] or layout["central_gutter"]:
        flags.append("تحقّق من وجود صفحتين أو عمودين وترتيب القراءة")
    if layout["blank_candidate"] and not layer.strip() and not force:
        info["page_type"] = "blank"
        flags.append("صفحة محتملة البياض، تأكّد من الصورة")
        result = dict(text="", method="blank", confidence=None, words=[])
    else:
        if layer.strip():
            info["alternatives"].append(dict(text=layer, model="pdf", confidence=None))
        if layout["dark"]:
            im = ImageOps.invert(im)
            flags.append("خلفية داكنة، عُكست نسخة التعرف فقط")
        angle = layout["deskew_degrees"]
        if mode == "heritage" or angle:
            im = ImageOps.autocontrast(im) if mode == "heritage" else im
            if angle:
                im = im.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
                flags.append("عُدّل الميل في نسخة التعرف، راجع الحواف")
        model_name = lang
        if mode != "fast" and (_DATA / "ara_best.traineddata").exists():
            model_name = "+".join("ara_best" if p == "ara" else p for p in lang.split("+"))
        line = crop != (0, 0, 1, 1) and _line_crop(im)
        try:
            result = _run(im, model_name, scale * 72, crop, rotation, angle, 7 if line else 3)
        except (ImportError, RuntimeError, ValueError, OSError) as tess_error:
            flags.append("تعذر Tesseract " + str(tess_error)[:90])
            if lang == "ara" and not line and mode != "fast":
                lines_seg, columns = hybrid.segments(im)
                if lines_seg:
                    rescue = hybrid.paddle(lines_seg)
                    if rescue["text"].strip():
                        flags.append("تعذر Tesseract، راجع قراءة PaddleOCR")
                        return {**info, **rescue, "columns": columns}
            if not (uncovered and usable and not force and not digital_rejected):
                raise
            flags.append("تعذّر فحص الصورة، أُبقيت الطبقة النصية للمراجعة")
            info["alternatives"] = []
            return dict(**info, text=layer, method="pdf", confidence=None, words=[])
        if line:
            flags.append("عولج التحديد كسطر واحد، تحقّق من حدود النص")
            if not result["text"].strip():
                result = _run(im, model_name, scale * 72, crop, rotation, angle, 3)
        if not line and mode != "fast":
            first = result
            diff = hybrid.distance(layer, first["text"]) if layer.strip() else None
            info["layer_distance"] = diff
            lines_seg, columns = hybrid.segments(im) if lang == "ara" else ([], False)
            info["columns"] = columns
            noisy_number = any(
                any(c.isdigit() for c in w["text"]) and any(c in w["text"] for c in ('"', "'")) for w in first["words"]
            )
            retry = (
                columns
                or noisy_number
                or mode in ("heritage", "compare")
                or suspect
                or uncovered
                or (first["confidence"] or 0) < 82
                or hybrid.odd(first["text"])
                or layout["central_gutter"]
                or (diff is not None and diff > 0.16)
                or any(w["confidence"] < 45 for w in first["words"])
            )
            if retry:
                candidates = [first]
                if lang == "ara" and lines_seg:
                    try:
                        alt = hybrid.paddle(lines_seg)
                        candidates.append(alt)
                    except Exception as e:
                        flags.append("تعذر PaddleOCR " + str(e)[:90])
                if len(candidates) < 2 or mode == "compare" or hybrid.distance(first["text"], candidates[-1]["text"]) > 0.12:
                    try:
                        alt = _run(hybrid.enhance(im), model_name, scale * 72, crop, rotation, angle, 6)
                        alt["variant"] = "bilateral-clahe"
                        candidates.append(alt)
                    except Exception as e:
                        flags.append("تعذر تحسين القراءة " + str(e)[:80])
                winner = hybrid.choose(candidates)
                if (
                    candidates[winner].get("variant")
                    and hybrid.distance(first["text"], candidates[winner]["text"]) < 0.025
                    and (first.get("confidence") or 0) >= 70
                    and not hybrid.odd(first["text"])
                ):
                    winner = 0
                if (
                    (columns or noisy_number)
                    and len(candidates) > 1
                    and candidates[1].get("provider")
                    and len(hybrid.key(candidates[1]["text"])) >= 0.85 * len(hybrid.key(first["text"]))
                ):
                    winner = 1
                if (
                    not images
                    and suspect
                    and candidates[winner].get("variant")
                    and first["words"]
                    and not columns
                    and not hybrid.odd(first["text"])
                    and len(hybrid.key(first["text"])) >= 0.85 * len(hybrid.key(candidates[winner]["text"]))
                    and any(
                        len(ln_s.split()) >= 3 and all(len(hybrid.key(t)) <= 2 for t in ln_s.split())
                        for ln_s in candidates[winner]["text"].splitlines()
                    )
                ):
                    winner = 0
                result = candidates.pop(winner)
                if any(hybrid.distance(result["text"], r["text"]) > 0.12 for r in candidates):
                    flags.append("اختلاف جوهري بين القراءات، راجع الصفحة")
                info["alternatives"].extend({k: v for k, v in r.items() if k != "words"} for r in candidates)
            if usable and not force and not digital_rejected and (not suspect or hybrid.distance(layer, result["text"]) <= 0.06 and not hybrid.odd(layer)):
                info["alternatives"] = [result] + [r for r in info["alternatives"] if r.get("model") != "pdf"]
                result = dict(text=layer, method="pdf", confidence=None, words=[])
            elif suspect and layer.strip():
                flags.append("لم تتطابق الطبقة مع الصورة، راجع البدائل")
        if result.get("layout_retry"):
            flags.append("أُعيد التعرف سطرًا بسطر، راجع اكتمال النص")
        low = sum(w["confidence"] < 60 for w in result["words"])
        if low:
            flags.append(f"{low} كلمة بثقة أقل من ٦٠")
        if result["confidence"] is not None and result["confidence"] < 70:
            flags.append("ثقة عامة منخفضة، راجع الأسطر والهوامش")
        pos = 0
        for w in result["words"]:
            start = result["text"].find(w["text"], pos)
            if start >= 0:
                pos = start + len(w["text"])
                w.update(start=start, end=pos)
        if not result["text"].strip():
            flags.append("لم يتعرف المحرك على نص، راجع الصورة")
            if layer.strip() and mode in ("auto", "fast") and not force:
                flags.append("أُبقيت الطبقة المضمنة لعدم توفر قراءة أخرى، تتطلب التحقق")
                result = dict(text=layer, method="pdf", confidence=None, words=[])
        elif len(result["text"]) < stats["length"] * 0.55 and crop == (0, 0, 1, 1):
            flags.append("النص أقصر كثيرًا من الطبقة المضمنة")
        if uncovered and usable and not force and not suspect and result["method"] == "ocr":
            info["alternatives"] = [result]
            result = dict(text=layer, method="pdf", confidence=None, words=[])
    if result.get("method") == "ocr":
        result.setdefault("provider", "Tesseract CPU")
    lines_cnt = Counter(s.strip() for s in result["text"].splitlines() if len(s.strip()) > 12)
    if any(k > 1 for k in lines_cnt.values()):
        flags.append("سطر مكرر محتمل")
    if not result["text"].strip() and result["method"] != "blank":
        result["method"] = "error"
    return {**info, **result}
