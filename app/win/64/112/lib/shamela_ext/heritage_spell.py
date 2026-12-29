# -*- coding: utf-8 -*-
"""Conservative Heritage Arabic OCR Spell-Correction & Verification Layer (Layer 3).

Strictly non-destructive, deterministic, and independent of OCR & database cores.
Enforces mandatory scientific guardrails:
- NEVER modifies proper names, narrators (Rijal), isnad chains, places, Qur'anic verses,
  hadith formulas, theological/jurisprudential/philosophical terminology, or vocalized words.
- NEVER paraphrases, guesses missing words, adds diacritics, or alters valid heritage orthography
  (such as Egyptian dotless final ya 'ى' or classical orthography).
- Flags ambiguous or low-confidence OCR spans as 'needs_review' with page verification reference.
"""
from __future__ import print_function

import re
import unicodedata


def strip_diacritics(word):
    return "".join(ch for ch in word if not unicodedata.combining(ch))


def has_diacritics(word):
    return any(unicodedata.combining(ch) > 0 for ch in word)


# Isnād & Rijal triggers: words immediately following (or within isnad chains) are protected
ISNAD_TRIGGERS = frozenset([
    "حدثنا", "وحدثنا", "حدثني", "وحدثني", "أخبرنا", "وأخبرنا", "اخبرنا",
    "أخبرني", "اخبرني", "أنبأنا", "انبأنا", "سمعت", "سمع", "حدثه", "أخبره",
    "عن", "وعن", "يرويه", "رواه", "روى", "روينا", "إسناده", "بإسناده", "بسنده",
    "بن", "ابن", "بنت", "أبو", "أبي", "أبا", "ابو", "ابي", "ابا", "أم", "ام", "آل",
    "الشيخ", "الإمام", "الامام", "السيد", "العلامة", "المحقق", "القاضي", "الحافظ",
])

QURAN_MARKERS = frozenset([
    "تعالى", "سبحانه", "عز", "وجل", "الآية", "الاية", "سورة", "قوله",
])

# Protected heritage terminology (kalām, fiqh, usūl, hadīth, rijāl, falsafah)
PROTECTED_HERITAGE_TERMS = frozenset([
    "الاستصحاب", "البراءة", "الاحتياط", "التخيير", "القياس", "الاستحسان",
    "المصالح", "التواتر", "المتواتر", "الآحاد", "المرسل", "المرفوع", "الموقوف",
    "المقطوع", "المضطرب", "الشاذ", "المعلل", "التدليس", "العنعنة", "المعنعن",
    "المضمر", "الموثق", "الحسن", "الصحيح", "الضعيف", "المجهول", "المهمل",
    "الجوهر", "العرض", "الهيولى", "الماهية", "الوجود", "الإمكان", "الوجوب",
    "القدم", "الحدوث", "البداء", "التقية", "العصمة", "الإمامة", "الشفاعة",
    "التوسل", "الرجعة", "الغيبة", "الولاية", "البصائر", "الكافي", "التهذيب",
    "الاستبصار", "الفقيه", "النجاشي", "الطوسي", "الكليني", "الصدوق", "المفيد",
    "المرتضى", "الطبرسي", "الحلي", "المجلسي", "الخوئي", "السيستاني", "البخاري",
    "مسلم", "الترمذي", "النسائي", "الشافعي", "أحمد", "مالك", "البيهقي", "الطبري",
])

# Strictly verified, impossible-orthography visual OCR dot/hamza hallucinations ONLY.
# Each entry maps (unvocalized exact token) -> (corrected token, reason, confidence, required_prev_set_or_None)
SAFE_VISUAL_OCR_FIXES = {
    # Impossible final hamza-on-ya 'ئ' in closed-class particles where OCR misread dust speck over 'ى'/'ي'
    "علئ": ("على", "خطأ بصري في OCR: همزة على ياء في حرف الجر «على»", 0.98, None),
    "فئ": ("في", "خطأ بصري في OCR: همزة على ياء في حرف الجر «في»", 0.98, None),
    "حتئ": ("حتى", "خطأ بصري في OCR: همزة على ياء في حرف «حتى»", 0.98, None),
    "متئ": ("متى", "خطأ بصري في OCR: همزة على ياء في «متى»", 0.97, None),
    "إلئ": ("إلى", "خطأ بصري في OCR: همزة على ياء في حرف الجر «إلى»", 0.98, None),
    "الئ": ("إلى", "خطأ بصري في OCR: التباس نهاية حرف الجر «إلى»", 0.94, None),
    "بلئ": ("بلى", "خطأ بصري في OCR: همزة على ياء في حرف الجواب «بلى»", 0.97, None),
    # Classic OCR dot-hallucination turning shaddah above Lafz al-Jalalah into taa marbuta ONLY in unambiguous collocations
    "اللة": (
        "الله",
        "خطأ بصري في OCR: قراءة الشدة نقطتين فوق الهاء في لفظ الجلالة",
        0.98,
        frozenset(["بسم", "رسول", "صلى", "سبحان", "شاء", "عبد", "وعبد", "كتاب", "دين", "سبيل", "رحمة", "لعنة", "بإذن", "عند", "واللة"]),
    ),
    "للة": (
        "لله",
        "خطأ بصري في OCR: قراءة الشدة نقطتين فوق الهاء في «لله»",
        0.98,
        frozenset(["الحمد", "وللة"]),
    ),
    # Impossible OCR duplicate lam/alef visual stutter in demonstrative pronouns
    "ذللك": ("ذلك", "خطأ بصري في OCR: تكرار حرف اللام في اسم الإشارة «ذلك»", 0.97, None),
    "كذللك": ("كذلك", "خطأ بصري في OCR: تكرار حرف اللام في «كذلك»", 0.97, None),
    "وهذأ": ("وهذا", "خطأ بصري في OCR: همزة زائدة فوق ألف اسم الإشارة «وهذا»", 0.97, None),
    "هذأ": ("هذا", "خطأ بصري في OCR: همزة زائدة فوق ألف اسم الإشارة «هذا»", 0.97, None),
}

_TOKEN_RE = re.compile(r"[\u0620-\u065F\u066E-\u06D3\u06D5-\u06ED\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF\ufffd]+")


def _in_quranic_brackets(text, pos):
    """Protect text inside Qur'anic brackets ﴿ ... ﴾ or ornate quotes."""
    open_idx = text.rfind("﴿", 0, pos)
    if open_idx != -1:
        close_idx = text.find("﴾", open_idx)
        if close_idx == -1 or close_idx >= pos:
            return True
    return False


def _looks_like_nisbah_or_proper(base_word, prev_base, prev2_base):
    """Protect narrator names, kunyas, patronymics, and nisbahs."""
    if base_word in PROTECTED_HERITAGE_TERMS or base_word in ISNAD_TRIGGERS:
        return True
    if prev_base in ISNAD_TRIGGERS or prev2_base in ("بن", "ابن", "أبو", "أبي", "أبا", "حدثنا", "أخبرنا", "عن"):
        return True
    # Protect nisbah adjectives capitalized in isnad/rijal contexts (الـ...ي)
    if base_word.startswith("ال") and len(base_word) >= 5 and base_word.endswith("ي"):
        return True
    return False


def _scan_field(text, field_target, page_no, ocr_meta):
    proposals = []
    if not text:
        return proposals

    tokens = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0)
        tokens.append((m.start(), m.end(), tok, strip_diacritics(tok)))

    verify_base = "pdf_page={};field={};method={};conf={}".format(
        page_no,
        field_target,
        (ocr_meta or {}).get("method", "unknown"),
        (ocr_meta or {}).get("confidence", "na"),
    )

    for idx, (start, end, tok, base) in enumerate(tokens):
        prev_base = tokens[idx - 1][3] if idx >= 1 else ""
        prev2_base = tokens[idx - 2][3] if idx >= 2 else ""

        # 1. Broken replacement character \ufffd -> NEVER guess; mark 'needs_review'
        if "\ufffd" in tok:
            proposals.append({
                "page_no": page_no,
                "field_target": field_target,
                "char_start": start,
                "char_end": end,
                "before_text": tok,
                "after_text": tok,
                "reason": "محرف غير مقروء (\ufffd) في المصدر — تُرك دون تخمين ويحتاج مراجعة بصرية",
                "confidence": 0.0,
                "status": "needs_review",
                "page_verify_ref": verify_base,
                "source_kind": "ocr_corrupt_char",
            })
            continue

        # 2. Never touch Qur'anic spans, vocalized words, or protected isnad/proper/terminology contexts
        if tok not in SAFE_VISUAL_OCR_FIXES:
            continue
        if _in_quranic_brackets(text, start):
            continue
        if prev_base in QURAN_MARKERS or prev2_base in QURAN_MARKERS:
            continue
        if has_diacritics(tok):
            continue
        if _looks_like_nisbah_or_proper(base, prev_base, prev2_base):
            continue

        # 3. Check strictly verified visual OCR fix table
        after_tok, reason, conf, req_prev = SAFE_VISUAL_OCR_FIXES[tok]
        if req_prev is not None and prev_base not in req_prev:
            # Ambiguous without clear collocation -> mark needs_review instead of auto-changing!
            proposals.append({
                "page_no": page_no,
                "field_target": field_target,
                "char_start": start,
                "char_end": end,
                "before_text": tok,
                "after_text": after_tok,
                "reason": reason + " (بانتظار التحقق من الصفحة الأصلية)",
                "confidence": 0.80,
                "status": "needs_review",
                "page_verify_ref": verify_base,
                "source_kind": "auto_visual_ocr",
            })
        else:
            meta = ocr_meta or {}
            # Digital words and ambiguous readings require the editor's consent.
            verify = (meta.get("method") in ("pdf", "qalam", "txt", "pdf_txt")
                      or tok == "فئ" or float(meta.get("confidence") or 0) < 75)
            status = "needs_review" if verify else ("approved" if conf >= 0.96 else "proposed")
            proposals.append({
                "page_no": page_no,
                "field_target": field_target,
                "char_start": start,
                "char_end": end,
                "before_text": tok,
                "after_text": after_tok,
                "reason": reason,
                "confidence": conf,
                "status": status,
                "page_verify_ref": verify_base,
                "source_kind": "auto_visual_ocr",
            })

    # 4. Incorporate OCR engine's own visual audit queue (evidence.audit review_queue) as 'needs_review'
    if field_target == "body" and ocr_meta:
        for item in (ocr_meta.get("review_queue") or []):
            words = item.get("words") or []
            reason_code = item.get("reason") or "check-image"
            for w in words[:4]:
                if not w or len(w) < 2:
                    continue
                pos = text.find(w)
                if pos != -1:
                    proposals.append({
                        "page_no": page_no,
                        "field_target": "body",
                        "char_start": pos,
                        "char_end": pos + len(w),
                        "before_text": w,
                        "after_text": w,
                        "reason": "موضع منخفض الثقة البصرية في OCR ({}) — يحتاج مراجعة الصفحة الأصلية".format(reason_code),
                        "confidence": 0.0,
                        "status": "needs_review",
                        "page_verify_ref": verify_base + ";region={}".format(item.get("region", 0)),
                        "source_kind": "ocr_visual_audit",
                    })
    return proposals


def analyze_page(raw_body, raw_foot="", page_no=1, ocr_meta=None):
    """Analyze raw Layer 2 body & footnote text and return non-destructive Layer 3 patch/review items."""
    out = []
    out.extend(_scan_field(raw_body or "", "body", page_no, ocr_meta))
    if raw_foot:
        out.extend(_scan_field(raw_foot, "foot", page_no, ocr_meta))
    return out
