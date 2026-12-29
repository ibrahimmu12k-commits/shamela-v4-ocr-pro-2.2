# -*- coding: utf-8 -*-
"""TXT and PDF+TXT Book Parser & Alignment Helper (Python 3.7+ and 3.12 compatible)."""
from __future__ import print_function

import os
import re

try:
    from shamela_ext import heritage_spell
except ImportError:
    import heritage_spell


_PAGE_SPLIT_RE = re.compile(
    r"(?:\f+|^\s*(?:===\s*صفحة\s*[0-9٠-٩]+\s*===|---\s*Page\s*[0-9]+\s*---|\[\s*ص\s*[:：]?\s*[0-9٠-٩]+\s*\])\s*$)",
    re.MULTILINE,
)
_HEADING_RE = re.compile(
    r"^\s*(?:#{1,4}\s+.+|(?:كتاب|باب|فصل|مبحث|المبحث|المطلب|مقدمة|خاتمة|تمهيد)\s+[^\n]{2,90})\s*$"
)
_FOOT_RULE_RE = re.compile(r"^\s*[_\-ـ─━═]{4,}\s*$")


def read_arabic_text_file(txt_path):
    """Read Arabic TXT safely preserving exact characters and diacritics."""
    with open(str(txt_path), "rb") as f:
        raw = f.read()
    # Decoding arbitrary even-length CP1256 input as native UTF-16 can
    # succeed with meaningless characters. Honor explicit byte order marks.
    encodings = ("utf-16",) if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "cp1256")
    for enc in encodings:
        try:
            text = raw.decode(enc)
            # Normalize CRLF -> LF only, never alter Arabic letters or diacritics
            return text.replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def split_page_body_foot(page_text):
    lines = (page_text or "").splitlines()
    if len(lines) >= 3:
        start_idx = max(1, int(len(lines) * 0.25))
        for i in range(start_idx, len(lines) - 1):
            if _FOOT_RULE_RE.match(lines[i]):
                body = "\n".join(lines[:i]).rstrip()
                foot = "\n".join(lines[i + 1 :]).strip()
                if foot:
                    return body, foot
    return page_text.strip("\n"), ""


def chunk_txt_into_pages(full_text, target_page_count=None, target_chars=2000):
    """Split TXT into logical pages. If target_page_count is set (PDF+TXT pair), align pages."""
    text = (full_text or "").strip("\n")
    if "\f" in text:
        exact = [part.strip("\n") for part in text.split("\f")]
        if not target_page_count or len(exact) == target_page_count:
            return exact
    if not text.strip():
        return [""] * max(1, target_page_count or 1)
    explicit_parts = [p.strip("\n") for p in _PAGE_SPLIT_RE.split(text) if p.strip()]
    if len(explicit_parts) > 1:
        if not target_page_count or len(explicit_parts) == target_page_count:
            return explicit_parts

    if target_page_count and target_page_count > 0:
        if len(explicit_parts) > 1 and len(explicit_parts) <= target_page_count:
            return explicit_parts + [""] * (target_page_count - len(explicit_parts))
        # Proportional paragraph alignment across target_page_count PDF pages
        paras = [p for p in text.split("\n\n") if p.strip()]
        if not paras:
            paras = [p for p in text.splitlines() if p.strip()]
        if len(paras) <= target_page_count:
            pages = list(paras)
            while len(pages) < target_page_count:
                pages.append("")
            return pages[:target_page_count]
        total_len = sum(len(p) for p in paras)
        per_page = max(1, total_len // target_page_count)
        pages = []
        buf = []
        cur_len = 0
        for p in paras:
            buf.append(p)
            cur_len += len(p)
            if cur_len >= per_page and len(pages) < target_page_count - 1:
                pages.append("\n\n".join(buf))
                buf = []
                cur_len = 0
        if buf:
            pages.append("\n\n".join(buf))
        while len(pages) < target_page_count:
            pages.append("")
        return pages

    # Standard TXT pagination by paragraph boundaries (~target_chars per page)
    paras = text.split("\n\n")
    pages = []
    buf = []
    cur = 0
    for p in paras:
        p_stripped = p.strip("\n")
        if not p_stripped:
            continue
        if len(p_stripped) > target_chars * 2:
            # Split very long single block on line boundaries
            for ln in p_stripped.splitlines():
                if cur + len(ln) > target_chars and buf:
                    pages.append("\n".join(buf))
                    buf = []
                    cur = 0
                buf.append(ln)
                cur += len(ln) + 1
            continue
        if cur + len(p_stripped) > target_chars and buf:
            pages.append("\n\n".join(buf))
            buf = []
            cur = 0
        buf.append(p_stripped)
        cur += len(p_stripped) + 2
    if buf:
        pages.append("\n\n".join(buf))
    return pages or [text]


def extract_toc_from_pages(pages):
    """Extract clean structural headings (باب / فصل / كتاب / #) without inventing titles."""
    toc = []
    seen = set()
    for pno, ptxt in enumerate(pages, 1):
        for raw_ln in (ptxt or "").splitlines()[:8]:
            ln = raw_ln.strip()
            if not ln or len(ln) > 95:
                continue
            if _HEADING_RE.match(ln):
                clean_title = re.sub(r"^#{1,4}\s+", "", ln).strip()
                key = (pno, clean_title)
                if clean_title and key not in seen:
                    seen.add(key)
                    toc.append({"page_no": pno, "parent_order": 0, "title_text": clean_title})
    return toc


def ingest_txt_into_layers(store, book_uid, txt_path, pdf_page_count=None, run_layer3=False):
    """Populate Layer 2, optional Layer 3, Layer 4, and TOC from a TXT source."""
    full_text = read_arabic_text_file(txt_path)
    pages = chunk_txt_into_pages(full_text, target_page_count=pdf_page_count)
    store.set_source_page_count(book_uid, len(pages))

    completed = store.get_completed_raw_pages(book_uid)
    with store.checkpoint_writer() as writer:
        for idx, ptxt in enumerate(pages, 1):
            if idx in completed:
                if store.get_raw_page(book_uid, idx)["raw_full_text"] != ptxt:
                    raise ValueError("تختلف صفحة النص عن النسخة المحفوظة")
                continue
            body, foot = split_page_body_foot(ptxt)
            pdf_pno = idx if pdf_page_count else None
            props = heritage_spell.analyze_page(body, foot, idx, {"method": "txt", "confidence": 100.0}) if run_layer3 else []
            store.save_layer2_page_checkpoint(
                writer=writer,
                proposals=props,
                job_id=None,
                book_uid=book_uid,
                page_no=idx,
                pdf_page_no=pdf_pno,
                printed_label=str(idx),
                raw_full_text=ptxt,
                raw_body=body,
                raw_foot=foot,
                method="pdf_txt" if pdf_page_count else "txt",
                confidence=100.0,
                ocr_meta={"method": "pdf_txt" if pdf_page_count else "txt", "source": os.path.basename(str(txt_path))},
            )
    toc = extract_toc_from_pages(pages)
    store.save_toc_entries(book_uid, toc)
    store.set_sync_state(book_uid, "ready_unindexed")
    return len(pages), len(toc)
