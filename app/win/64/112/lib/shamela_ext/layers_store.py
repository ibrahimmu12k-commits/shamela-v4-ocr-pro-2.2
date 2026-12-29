# -*- coding: utf-8 -*-
"""Independent 4-Layer Storage & Atomic Checkpointing Engine (Python 3.7+ & 3.12 compatible).

Layer 1 (layer1_sources): Original unmodified PDF/TXT metadata & SHA-256 fingerprint.
Layer 2 (layer2_raw_pages): Immutable raw OCR/TXT output per page (protected against overwrite).
Layer 3 (layer3_patches): Non-destructive Patch/Overlay store with full undo & disable support.
Layer 4 (layer4_rendered_pages): Deterministically rendered text for display & Shamela indexing.
"""
from __future__ import print_function

from contextlib import contextmanager
import hashlib
import json
import os
import shutil
import sqlite3
import time
import uuid
import tempfile
from pathlib import Path


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_text(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


SCHEMA_SQL = """
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS global_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

INSERT OR IGNORE INTO global_settings (key, value) VALUES ('layer3_global_enabled', '1');

CREATE TABLE IF NOT EXISTS layer1_sources (
    book_uid TEXT PRIMARY KEY,
    shamela_book_id INTEGER UNIQUE,
    book_title TEXT NOT NULL,
    author_name TEXT,
    author_id INTEGER,
    author_death INTEGER,
    category_id INTEGER NOT NULL DEFAULT 39,
    edition_label TEXT NOT NULL DEFAULT '',
    part_default TEXT NOT NULL DEFAULT '1',
    source_type TEXT NOT NULL CHECK (source_type IN ('pdf', 'txt', 'pdf_txt', 'pdf_to_txt_only')),
    original_pdf_path TEXT,
    vault_pdf_path TEXT,
    shamela_pdf_rel TEXT,
    pdf_sha256 TEXT,
    pdf_size_bytes INTEGER,
    original_txt_path TEXT,
    vault_txt_path TEXT,
    txt_sha256 TEXT,
    total_pages INTEGER NOT NULL DEFAULT 0,
    correction_layer_enabled INTEGER NOT NULL DEFAULT 1,
    sync_state TEXT NOT NULL DEFAULT 'pending' CHECK (
        sync_state IN ('pending', 'converting', 'paused', 'ready_unindexed', 'indexed', 'converted_txt', 'failed')
    ),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_l1_pdf_sha ON layer1_sources(pdf_sha256);
CREATE INDEX IF NOT EXISTS idx_l1_txt_sha ON layer1_sources(txt_sha256);
CREATE INDEX IF NOT EXISTS idx_l1_shamela_id ON layer1_sources(shamela_book_id);

CREATE TABLE IF NOT EXISTS conversion_jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    book_uid TEXT NOT NULL REFERENCES layer1_sources(book_uid) ON DELETE CASCADE,
    job_kind TEXT NOT NULL CHECK (job_kind IN ('pdf_to_txt', 'import_book')),
    ocr_mode TEXT NOT NULL DEFAULT 'auto',
    out_txt_path TEXT,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (
        status IN ('queued', 'running', 'paused', 'interrupted', 'completed', 'failed')
    ),
    total_pages INTEGER NOT NULL DEFAULT 0,
    done_pages INTEGER NOT NULL DEFAULT 0,
    last_page_completed INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS layer2_raw_pages (
    book_uid TEXT NOT NULL REFERENCES layer1_sources(book_uid) ON DELETE CASCADE,
    page_no INTEGER NOT NULL,
    pdf_page_no INTEGER,
    part_label TEXT NOT NULL DEFAULT '1',
    printed_label TEXT NOT NULL DEFAULT '',
    raw_full_text TEXT NOT NULL,
    raw_body TEXT NOT NULL,
    raw_foot TEXT NOT NULL DEFAULT '',
    method TEXT NOT NULL DEFAULT 'ocr',
    confidence REAL,
    ocr_meta_json TEXT NOT NULL DEFAULT '{}',
    raw_sha256 TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (book_uid, page_no)
);

-- Enforce Layer 2 immutability: raw OCR/TXT text can NEVER be mutated in place
CREATE TRIGGER IF NOT EXISTS trg_layer2_immutable_update
BEFORE UPDATE ON layer2_raw_pages
BEGIN
    SELECT RAISE(ABORT, 'Layer 2 raw OCR text is immutable and cannot be modified');
END;

CREATE TABLE IF NOT EXISTS layer3_patches (
    patch_id INTEGER PRIMARY KEY AUTOINCREMENT,
    book_uid TEXT NOT NULL REFERENCES layer1_sources(book_uid) ON DELETE CASCADE,
    page_no INTEGER NOT NULL,
    field_target TEXT NOT NULL CHECK (field_target IN ('body', 'foot')),
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    before_text TEXT NOT NULL,
    after_text TEXT NOT NULL,
    reason TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL CHECK (
        status IN ('proposed', 'approved', 'rejected', 'needs_review', 'undone')
    ),
    page_verify_ref TEXT NOT NULL DEFAULT '',
    source_kind TEXT NOT NULL DEFAULT 'auto_visual_ocr',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_l3_book_page ON layer3_patches(book_uid, page_no, status);

CREATE TABLE IF NOT EXISTS layer4_rendered_pages (
    book_uid TEXT NOT NULL REFERENCES layer1_sources(book_uid) ON DELETE CASCADE,
    page_no INTEGER NOT NULL,
    pdf_page_no INTEGER,
    part_label TEXT NOT NULL DEFAULT '1',
    printed_label TEXT NOT NULL DEFAULT '',
    rendered_body TEXT NOT NULL,
    rendered_foot TEXT NOT NULL DEFAULT '',
    rendered_full_text TEXT NOT NULL,
    applied_patch_count INTEGER NOT NULL DEFAULT 0,
    needs_review_count INTEGER NOT NULL DEFAULT 0,
    rendered_sha256 TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (book_uid, page_no)
);

CREATE TABLE IF NOT EXISTS book_toc_entries (
    toc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    book_uid TEXT NOT NULL REFERENCES layer1_sources(book_uid) ON DELETE CASCADE,
    entry_order INTEGER NOT NULL,
    page_no INTEGER NOT NULL,
    parent_order INTEGER NOT NULL DEFAULT 0,
    title_text TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_added_order ON layer1_sources(created_at DESC, shamela_book_id DESC);
CREATE INDEX IF NOT EXISTS idx_source_state ON layer1_sources(sync_state, shamela_book_id);
CREATE INDEX IF NOT EXISTS idx_latest_job ON conversion_jobs(book_uid, job_id DESC);
CREATE INDEX IF NOT EXISTS idx_raw_method ON layer2_raw_pages(book_uid, method);
CREATE INDEX IF NOT EXISTS idx_patch_status ON layer3_patches(book_uid, status, page_no);
CREATE INDEX IF NOT EXISTS idx_toc_order ON book_toc_entries(book_uid, entry_order);

CREATE TABLE IF NOT EXISTS native_index_state (
    book_uid TEXT PRIMARY KEY REFERENCES layer1_sources(book_uid) ON DELETE CASCADE,
    fingerprint TEXT NOT NULL
);
"""


def apply_patches_deterministic(raw_text, approved_patches):
    """Pure deterministic patch application on raw text.

    Skips any overlapping or mismatched patch rather than corrupting text.
    """
    if not approved_patches:
        return raw_text, 0
    # Sort ascending by char_start, verify non-overlap and exact match
    valid = []
    last_end = -1
    for p in sorted(approved_patches, key=lambda x: (x["char_start"], x["char_end"])):
        s = int(p["char_start"])
        e = int(p["char_end"])
        before = p["before_text"]
        after = p["after_text"]
        if s < 0 or e < s or e > len(raw_text):
            continue
        if s < last_end:
            continue
        if raw_text[s:e] != before:
            continue
        valid.append((s, e, after))
        last_end = e

    if not valid:
        return raw_text, 0

    out = list(raw_text)
    for s, e, after in reversed(valid):
        out[s:e] = list(after)
    return "".join(out), len(valid)


class LayersStore(object):
    CUSTOM_BOOK_ID_START = 500001

    def __init__(self, db_path, vault_dir=None):
        self.db_path = str(db_path)
        parent = os.path.dirname(os.path.abspath(self.db_path))
        os.makedirs(parent, exist_ok=True)
        self.vault_dir = str(vault_dir) if vault_dir else os.path.join(parent, "custom_vault")
        os.makedirs(self.vault_dir, exist_ok=True)
        self._init_db()

    def _connect(self, readonly=False):
        target = Path(self.db_path).resolve().as_uri() + "?mode=ro" if readonly else self.db_path
        con = sqlite3.connect(target, uri=readonly, timeout=30.0)
        try:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA busy_timeout=30000")
            con.execute("PRAGMA foreign_keys=ON")
            con.execute("PRAGMA query_only=ON" if readonly else "PRAGMA synchronous=NORMAL")
            return con
        except BaseException:
            con.close()
            raise

    def _init_db(self):
        con = self._connect()
        try:
            # A second process can enter during the first switch to WAL.
            for attempt in range(6):
                try:
                    if con.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                        raise RuntimeError("تعذر تفعيل WAL لمخزن الطبقات")
                    break
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc).lower() or attempt == 5:
                        raise
                    time.sleep(0.025 * 2 ** attempt)
            if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_index_state'").fetchone():
                return
            con.executescript(SCHEMA_SQL)
            cols = {r[1] for r in con.execute("PRAGMA table_info(conversion_jobs)")}
            if "job_options_json" not in cols:
                con.execute("ALTER TABLE conversion_jobs ADD COLUMN job_options_json TEXT NOT NULL DEFAULT '{}'")
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()

    @contextmanager
    def checkpoint_writer(self):
        """Own one connection per writer thread. Each page remains a separate transaction."""
        con = self._connect()
        try:
            yield con
        finally:
            con.close()

    def integrity_check(self):
        con = self._connect(readonly=True)
        try:
            row = con.execute("PRAGMA integrity_check(1)").fetchone()
            return row[0] == "ok"
        finally:
            con.close()

    def allocate_shamela_book_id(self, existing_max_in_master=0):
        con = self._connect(readonly=True)
        try:
            row = con.execute("SELECT COALESCE(MAX(shamela_book_id), 0) FROM layer1_sources").fetchone()
            local_max = int(row[0] or 0)
            return max(self.CUSTOM_BOOK_ID_START, local_max + 1, int(existing_max_in_master or 0) + 1)
        finally:
            con.close()

    def find_duplicate_book(self, pdf_sha256=None, txt_sha256=None, edition_label=""):
        """Prevent unintended duplicate book imports while distinguishing different editions."""
        con = self._connect(readonly=True)
        try:
            if pdf_sha256 and txt_sha256:
                row = con.execute(
                    "SELECT * FROM layer1_sources WHERE source_type != 'pdf_to_txt_only' "
                    "AND pdf_sha256 = ? AND txt_sha256 = ? AND edition_label = ? LIMIT 1",
                    (pdf_sha256, txt_sha256, edition_label or ""),
                ).fetchone()
                if row:
                    return dict(row)
            elif pdf_sha256:
                row = con.execute(
                    "SELECT * FROM layer1_sources WHERE source_type != 'pdf_to_txt_only' "
                    "AND pdf_sha256 = ? AND (txt_sha256 IS NULL OR txt_sha256 = '') AND edition_label = ? LIMIT 1",
                    (pdf_sha256, edition_label or ""),
                ).fetchone()
                if row:
                    return dict(row)
            elif txt_sha256:
                row = con.execute(
                    "SELECT * FROM layer1_sources WHERE source_type != 'pdf_to_txt_only' "
                    "AND txt_sha256 = ? AND (pdf_sha256 IS NULL OR pdf_sha256 = '') AND edition_label = ? LIMIT 1",
                    (txt_sha256, edition_label or ""),
                ).fetchone()
                if row:
                    return dict(row)
            return None
        finally:
            con.close()

    def register_layer1_source(
        self,
        book_title,
        source_type,
        category_id=39,
        author_name="",
        author_id=None,
        author_death=None,
        edition_label="",
        part_default="1",
        pdf_path=None,
        txt_path=None,
        shamela_book_id=None,
        allow_reuse_for_conversion=False,
        conversion_mode=None,
        skip_manuscripts=None,
    ):
        """Copy original PDF/TXT verbatim (zero modification/compression) into vault & record SHA-256."""
        now = int(time.time())
        pdf_sha = sha256_file(pdf_path) if pdf_path else None
        pdf_size = os.path.getsize(pdf_path) if pdf_path else None
        txt_sha = sha256_file(txt_path) if txt_path else None

        if source_type == "pdf_to_txt_only" and allow_reuse_for_conversion and pdf_sha:
            con = self._connect(readonly=True)
            try:
                rows = con.execute(
                    "SELECT s.*, j.ocr_mode, j.job_options_json, j.status AS job_status "
                    "FROM layer1_sources s JOIN conversion_jobs j ON s.book_uid = j.book_uid "
                    "WHERE s.source_type = 'pdf_to_txt_only' AND s.pdf_sha256 = ? "
                    "AND j.job_id = (SELECT MAX(job_id) FROM conversion_jobs WHERE book_uid = s.book_uid) "
                    "ORDER BY j.job_id DESC", (pdf_sha,))
                for existing in rows:
                    opts = json.loads(existing["job_options_json"] or "{}")
                    if conversion_mode is not None and (
                        existing["ocr_mode"] != conversion_mode or
                        opts.get("skip_manuscripts") != skip_manuscripts or
                        (existing["job_status"] == "completed" and opts.get("release") != "cpu-2")
                    ):
                        continue
                    source = self._local_source(existing)
                    if os.path.isfile(source["vault_pdf_path"] or ""):
                        return source, True
            finally:
                con.close()

        if source_type != "pdf_to_txt_only":
            dup = self.find_duplicate_book(pdf_sha256=pdf_sha, txt_sha256=txt_sha, edition_label=edition_label)
            if dup:
                raise ValueError(
                    "هذا الكتاب بنفس البصمة والطبعة مضاف مسبقاً برقم ({}) وعنوان «{}».".format(
                        dup.get("shamela_book_id") or dup["book_uid"], dup["book_title"]
                    )
                )

        book_uid = uuid.uuid4().hex
        book_vault = os.path.join(self.vault_dir, book_uid)
        os.makedirs(book_vault)

        vault_pdf = None
        if pdf_path:
            ext = os.path.splitext(str(pdf_path))[1] or ".pdf"
            vault_pdf = os.path.join(book_vault, "source_original" + ext.lower())
            shutil.copyfile(str(pdf_path), vault_pdf)
            if sha256_file(vault_pdf) != pdf_sha:
                raise RuntimeError("فشل التحقق من تطابق بصمة ملف PDF المنسوخ للطبقة الأولى")

        vault_txt = None
        if txt_path:
            vault_txt = os.path.join(book_vault, "source_original.txt")
            shutil.copyfile(str(txt_path), vault_txt)
            if sha256_file(vault_txt) != txt_sha:
                raise RuntimeError("فشل التحقق من تطابق بصمة ملف TXT المنسوخ للطبقة الأولى")

        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            if source_type != "pdf_to_txt_only" and (pdf_sha or txt_sha):
                # Re-check inside the write transaction after the potentially long vault copy.
                duplicate = con.execute(
                    "SELECT 1 FROM layer1_sources WHERE source_type != 'pdf_to_txt_only' "
                    "AND pdf_sha256 IS ? AND txt_sha256 IS ? AND edition_label=? LIMIT 1",
                    (pdf_sha, txt_sha, (edition_label or "").strip()),
                ).fetchone()
                if duplicate:
                    raise ValueError("أضيف الكتاب نفسه أثناء نسخ الملف")
            con.execute(
                """
                INSERT INTO layer1_sources (
                    book_uid, shamela_book_id, book_title, author_name, author_id, author_death,
                    category_id, edition_label, part_default, source_type,
                    original_pdf_path, vault_pdf_path, pdf_sha256, pdf_size_bytes,
                    original_txt_path, vault_txt_path, txt_sha256,
                    total_pages, correction_layer_enabled, sync_state, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1, 'pending', ?, ?)
                """,
                (
                    book_uid,
                    shamela_book_id,
                    book_title.strip(),
                    (author_name or "").strip() or None,
                    author_id,
                    author_death,
                    int(category_id or 39),
                    (edition_label or "").strip(),
                    (part_default or "1").strip(),
                    source_type,
                    str(pdf_path) if pdf_path else None,
                    vault_pdf,
                    pdf_sha,
                    pdf_size,
                    str(txt_path) if txt_path else None,
                    vault_txt,
                    txt_sha,
                    now,
                    now,
                ),
            )
            row = con.execute("SELECT * FROM layer1_sources WHERE book_uid = ?", (book_uid,)).fetchone()
            con.commit()
            return dict(row), False
        except Exception:
            if con.in_transaction:
                con.rollback()
                shutil.rmtree(book_vault)
            raise
        finally:
            con.close()

    def _local_source(self, row):
        """Prefer the vault beside this database when the portable directory has moved."""
        source = dict(row)
        uid = source["book_uid"]
        if len(uid) == 32 and all(c in "0123456789abcdef" for c in uid):
            for kind in ("pdf", "txt"):
                field = "vault_" + kind + "_path"
                local = os.path.join(self.vault_dir, uid, "source_original." + kind)
                if source.get(field) and os.path.isfile(local):
                    source[field] = local
        return source

    def get_layer1_source(self, book_uid):
        con = self._connect(readonly=True)
        try:
            row = con.execute("SELECT * FROM layer1_sources WHERE book_uid = ?", (book_uid,)).fetchone()
            return self._local_source(row) if row else None
        finally:
            con.close()

    def get_layer1_by_shamela_id(self, shamela_book_id):
        con = self._connect(readonly=True)
        try:
            row = con.execute(
                "SELECT * FROM layer1_sources WHERE shamela_book_id = ?", (int(shamela_book_id),)
            ).fetchone()
            return self._local_source(row) if row else None
        finally:
            con.close()

    def set_source_page_count(self, book_uid, total_pages):
        con = self._connect(readonly=False)
        try:
            con.execute(
                "UPDATE layer1_sources SET total_pages = ?, updated_at = ? WHERE book_uid = ? AND total_pages != ?",
                (int(total_pages), int(time.time()), book_uid, int(total_pages)),
            )
            con.commit()
        finally:
            con.close()

    def set_sync_state(self, book_uid, sync_state, shamela_book_id=None, shamela_pdf_rel=None):
        now = int(time.time())
        con = self._connect(readonly=False)
        try:
            if shamela_book_id is not None:
                con.execute(
                    "UPDATE layer1_sources SET sync_state = ?, shamela_book_id = ?, shamela_pdf_rel = COALESCE(?, shamela_pdf_rel), updated_at = ? WHERE book_uid = ?",
                    (sync_state, int(shamela_book_id), shamela_pdf_rel, now, book_uid),
                )
            else:
                con.execute(
                    "UPDATE layer1_sources SET sync_state = ?, shamela_pdf_rel = COALESCE(?, shamela_pdf_rel), updated_at = ? WHERE book_uid = ?",
                    (sync_state, shamela_pdf_rel, now, book_uid),
                )
            con.commit()
        finally:
            con.close()

    def create_or_resume_job(self, book_uid, job_kind, ocr_mode="auto", out_txt_path=None, job_options=None):
        now = int(time.time())
        opts_json = json.dumps(job_options, ensure_ascii=False) if job_options is not None else None
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            existing = con.execute(
                "SELECT * FROM conversion_jobs WHERE book_uid = ? AND job_kind = ? ORDER BY job_id DESC LIMIT 1",
                (book_uid, job_kind),
            ).fetchone()
            if existing and existing["status"] != "completed":
                old_opts = json.loads(existing["job_options_json"] or "{}")
                skip_changed = ("skip_manuscripts" in old_opts and job_options is not None and
                                old_opts["skip_manuscripts"] != job_options.get("skip_manuscripts", old_opts["skip_manuscripts"]))
                if (ocr_mode != existing["ocr_mode"] or skip_changed) and con.execute(
                    "SELECT 1 FROM layer2_raw_pages WHERE book_uid = ? LIMIT 1", (book_uid,)
                ).fetchone():
                    raise ValueError("استأنف بنفس وضع التحويل وإعداد المخطوطات، أو اختر اسم طبعة مختلفاً لتحويل جديد.")
                if out_txt_path or (ocr_mode and ocr_mode != existing["ocr_mode"]) or opts_json is not None:
                    con.execute(
                        "UPDATE conversion_jobs SET out_txt_path = COALESCE(?, out_txt_path), ocr_mode = ?, "
                        "job_options_json = COALESCE(?, job_options_json), updated_at = ? WHERE job_id = ?",
                        (
                            str(out_txt_path) if out_txt_path else None,
                            str(ocr_mode or existing["ocr_mode"]),
                            opts_json,
                            now,
                            existing["job_id"],
                        ),
                    )
                    con.commit()
                row = con.execute("SELECT * FROM conversion_jobs WHERE job_id = ?", (existing["job_id"],)).fetchone()
                return dict(row)
            cur = con.execute(
                """
                INSERT INTO conversion_jobs (
                    book_uid, job_kind, ocr_mode, out_txt_path, job_options_json, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)
                """,
                (
                    book_uid,
                    job_kind,
                    ocr_mode,
                    str(out_txt_path) if out_txt_path else None,
                    opts_json if opts_json is not None else "{}",
                    now,
                    now,
                ),
            )
            job_id = cur.lastrowid
            con.commit()
            row = con.execute("SELECT * FROM conversion_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row)
        finally:
            con.close()

    def get_job(self, job_id):
        con = self._connect(readonly=True)
        try:
            row = con.execute("SELECT * FROM conversion_jobs WHERE job_id = ?", (int(job_id),)).fetchone()
            return dict(row) if row else None
        finally:
            con.close()

    def update_job_status(self, job_id, status, total_pages=None, done_pages=None, error=None):
        now = int(time.time())
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            job = con.execute("SELECT * FROM conversion_jobs WHERE job_id = ?", (int(job_id),)).fetchone()
            if not job:
                return
            tp = int(total_pages) if total_pages is not None else job["total_pages"]
            dp = int(done_pages) if done_pages is not None else job["done_pages"]
            con.execute(
                """
                UPDATE conversion_jobs
                SET status = ?, total_pages = ?, done_pages = ?, error_message = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (status, tp, dp, error, now, int(job_id)),
            )
            src_state = None
            if status == "running":
                src_state = "converting"
            elif status in ("paused", "interrupted"):
                src_state = "paused"
            elif status == "failed":
                src_state = "failed"
            elif status == "completed":
                src = con.execute("SELECT source_type, sync_state FROM layer1_sources WHERE book_uid = ?", (job["book_uid"],)).fetchone()
                if src and src["source_type"] == "pdf_to_txt_only":
                    src_state = "converted_txt"
                elif src and src["sync_state"] != "indexed":
                    src_state = "ready_unindexed"
            if src_state:
                con.execute(
                    "UPDATE layer1_sources SET sync_state = ?, updated_at = ? WHERE book_uid = ?",
                    (src_state, now, job["book_uid"]),
                )
            con.commit()
        finally:
            con.close()

    def get_method_counts(self, book_uid):
        con = self._connect(readonly=True)
        try:
            return dict(con.execute(
                "SELECT method, COUNT(*) FROM layer2_raw_pages WHERE book_uid = ? GROUP BY method",
                (book_uid,),
            ))
        finally:
            con.close()

    def get_completed_raw_pages(self, book_uid):
        con = self._connect(readonly=True)
        try:
            rows = con.execute("SELECT page_no FROM layer2_raw_pages WHERE book_uid = ?", (book_uid,)).fetchall()
            return set(int(r[0]) for r in rows)
        finally:
            con.close()

    def save_layer2_page_checkpoint(
        self,
        job_id,
        book_uid,
        page_no,
        pdf_page_no,
        printed_label,
        raw_full_text,
        raw_body,
        raw_foot,
        method="ocr",
        confidence=None,
        ocr_meta=None,
        part_label=None,
        proposals=None,
        writer=None,
    ):
        """Atomically persist immutable Layer 2 raw page and update job checkpoint."""
        now = int(time.time())
        raw_sha = sha256_text(raw_full_text)
        meta_json = json.dumps(ocr_meta or {}, ensure_ascii=False)
        if int(page_no) < 1 or method == "error":
            raise ValueError("تعذر حفظ صفحة غير صالحة")
        con = writer if writer is not None else self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            if part_label is None:
                src = con.execute("SELECT part_default FROM layer1_sources WHERE book_uid = ?", (book_uid,)).fetchone()
                part_label = src["part_default"] if src else "1"
            exists = con.execute(
                "SELECT 1 FROM layer2_raw_pages WHERE book_uid = ? AND page_no = ?",
                (book_uid, int(page_no)),
            ).fetchone()
            if not exists:
                con.execute(
                    """
                    INSERT INTO layer2_raw_pages (
                        book_uid, page_no, pdf_page_no, part_label, printed_label,
                        raw_full_text, raw_body, raw_foot, method, confidence,
                        ocr_meta_json, raw_sha256, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        book_uid,
                        int(page_no),
                        int(pdf_page_no) if pdf_page_no is not None else None,
                        str(part_label or "1"),
                        str(printed_label or page_no),
                        raw_full_text,
                        raw_body,
                        raw_foot or "",
                        method,
                        confidence,
                        meta_json,
                        raw_sha,
                        now,
                    ),
                )
            if not exists:
                if proposals:
                    if any(int(p["page_no"]) != int(page_no) for p in proposals):
                        raise ValueError("مقترحات التصحيح تخص صفحة أخرى")
                    self._save_proposals_in_tx(con, book_uid, proposals, True)
                else:
                    self._rebuild_page_in_tx(con, book_uid, page_no)
            if job_id and not exists:
                # The worker reconciles the counter once at resume. Avoid COUNT(*) per page.
                updated = con.execute(
                    "UPDATE conversion_jobs SET done_pages=done_pages+1, "
                    "last_page_completed=?, updated_at=? WHERE job_id=? AND book_uid=?",
                    (int(page_no), now, int(job_id), book_uid),
                )
                if updated.rowcount != 1:
                    raise ValueError("مهمة التحويل لا تطابق الكتاب")
            con.commit()
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            if writer is None:
                con.close()

    def is_layer3_active(self, con, book_uid):
        g = con.execute("SELECT value FROM global_settings WHERE key = 'layer3_global_enabled'").fetchone()
        if g and g[0] == "0":
            return False
        b = con.execute(
            "SELECT correction_layer_enabled FROM layer1_sources WHERE book_uid = ?", (book_uid,)
        ).fetchone()
        return bool(b and int(b[0]) == 1)

    def _rebuild_page_in_tx(self, con, book_uid, page_no):
        raw = con.execute(
            "SELECT * FROM layer2_raw_pages WHERE book_uid = ? AND page_no = ?",
            (book_uid, int(page_no)),
        ).fetchone()
        if not raw:
            return
        active = self.is_layer3_active(con, book_uid)
        if active:
            body_patches = [
                dict(r)
                for r in con.execute(
                    "SELECT * FROM layer3_patches WHERE book_uid = ? AND page_no = ? AND field_target = 'body' AND status = 'approved' ORDER BY char_start",
                    (book_uid, int(page_no)),
                ).fetchall()
            ]
            foot_patches = [
                dict(r)
                for r in con.execute(
                    "SELECT * FROM layer3_patches WHERE book_uid = ? AND page_no = ? AND field_target = 'foot' AND status = 'approved' ORDER BY char_start",
                    (book_uid, int(page_no)),
                ).fetchall()
            ]
            needs_rev = con.execute(
                "SELECT COUNT(*) FROM layer3_patches WHERE book_uid = ? AND page_no = ? AND status = 'needs_review'",
                (book_uid, int(page_no)),
            ).fetchone()[0]
        else:
            body_patches = []
            foot_patches = []
            needs_rev = 0

        r_body, n_b = apply_patches_deterministic(raw["raw_body"], body_patches)
        r_foot, n_f = apply_patches_deterministic(raw["raw_foot"], foot_patches)
        applied_total = n_b + n_f

        if applied_total == 0 and not raw["raw_foot"]:
            r_full = raw["raw_full_text"] if not active else r_body
        else:
            r_full = (r_body + ("\n" + ("─" * 16) + "\n" + r_foot if r_foot else ""))

        now = int(time.time())
        con.execute(
            """
            INSERT OR REPLACE INTO layer4_rendered_pages (
                book_uid, page_no, pdf_page_no, part_label, printed_label,
                rendered_body, rendered_foot, rendered_full_text,
                applied_patch_count, needs_review_count, rendered_sha256, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                book_uid,
                int(page_no),
                raw["pdf_page_no"],
                raw["part_label"],
                raw["printed_label"],
                r_body,
                r_foot,
                r_full,
                applied_total,
                int(needs_rev),
                sha256_text(r_full),
                now,
            ),
        )

    def rebuild_layer4_page(self, book_uid, page_no):
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            self._rebuild_page_in_tx(con, book_uid, page_no)
            con.commit()
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            con.close()

    def rebuild_layer4_book(self, book_uid, missing_only=False):
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            pages = [
                r[0]
                for r in con.execute(
                    "SELECT r.page_no FROM layer2_raw_pages r WHERE r.book_uid = ? " +
                    ("AND NOT EXISTS (SELECT 1 FROM layer4_rendered_pages l "
                     "WHERE l.book_uid=r.book_uid AND l.page_no=r.page_no) " if missing_only else "") +
                    "ORDER BY r.page_no",
                    (book_uid,),
                ).fetchall()
            ]
            for pno in pages:
                self._rebuild_page_in_tx(con, book_uid, pno)
            con.commit()
            return len(pages)
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            con.close()

    def _save_proposals_in_tx(self, con, book_uid, proposals, auto_approve_high_conf):
        now = int(time.time())
        affected_pages = set()
        for p in proposals:
            pno = int(p["page_no"])
            affected_pages.add(pno)
            status = p.get("status") or "proposed"
            if status == "proposed" and auto_approve_high_conf and float(p.get("confidence", 0.0)) >= 0.96:
                status = "approved"
            con.execute(
                """
                INSERT INTO layer3_patches (
                    book_uid, page_no, field_target, char_start, char_end,
                    before_text, after_text, reason, confidence, status,
                    page_verify_ref, source_kind, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    book_uid,
                    pno,
                    p.get("field_target", "body"),
                    int(p["char_start"]),
                    int(p["char_end"]),
                    p["before_text"],
                    p["after_text"],
                    p["reason"],
                    float(p.get("confidence", 0.0)),
                    status,
                    p.get("page_verify_ref", ""),
                    p.get("source_kind", "auto_visual_ocr"),
                    now,
                    now,
                ),
            )
        for pno in affected_pages:
            self._rebuild_page_in_tx(con, book_uid, pno)

    def save_layer3_proposals(self, book_uid, proposals, auto_approve_high_conf=True):
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            self._save_proposals_in_tx(con, book_uid, proposals, auto_approve_high_conf)
            con.commit()
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            con.close()

    def set_patch_status(self, patch_id, new_status):
        """Approve, reject, or undo ('undone') a single Layer 3 patch non-destructively."""
        if new_status not in ("approved", "rejected", "undone", "needs_review", "proposed"):
            raise ValueError("حالة التصحيح غير صالحة")
        now = int(time.time())
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT book_uid, page_no FROM layer3_patches WHERE patch_id = ?", (int(patch_id),)).fetchone()
            if not row:
                con.rollback()
                return False
            con.execute(
                "UPDATE layer3_patches SET status = ?, updated_at = ? WHERE patch_id = ?",
                (new_status, now, int(patch_id)),
            )
            self._rebuild_page_in_tx(con, row["book_uid"], row["page_no"])
            con.commit()
            return True
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            con.close()

    def undo_patch(self, patch_id):
        return self.set_patch_status(patch_id, "undone")

    def undo_all_patches(self, book_uid):
        now = int(time.time())
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            con.execute(
                "UPDATE layer3_patches SET status = 'undone', updated_at = ? WHERE book_uid = ? AND status = 'approved'",
                (now, book_uid),
            )
            pages = [
                r[0]
                for r in con.execute("SELECT page_no FROM layer2_raw_pages WHERE book_uid = ?", (book_uid,)).fetchall()
            ]
            for pno in pages:
                self._rebuild_page_in_tx(con, book_uid, pno)
            con.commit()
            return len(pages)
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            con.close()

    def set_book_layer3_enabled(self, book_uid, enabled):
        """Disable or re-enable Layer 3 completely for a book and rebuild Layer 4 from Layer 2."""
        now = int(time.time())
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            con.execute(
                "UPDATE layer1_sources SET correction_layer_enabled = ?, updated_at = ? WHERE book_uid = ?",
                (1 if enabled else 0, now, book_uid),
            )
            pages = [
                r[0]
                for r in con.execute("SELECT page_no FROM layer2_raw_pages WHERE book_uid = ?", (book_uid,)).fetchall()
            ]
            for pno in pages:
                self._rebuild_page_in_tx(con, book_uid, pno)
            con.commit()
            return len(pages)
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            con.close()

    def set_global_layer3_enabled(self, enabled):
        """Programmatically disable/enable Layer 3 across all custom books without losing raw text or OCR."""
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            con.execute(
                "INSERT OR REPLACE INTO global_settings (key, value) VALUES ('layer3_global_enabled', ?)",
                ("1" if enabled else "0",),
            )
            books = [r[0] for r in con.execute("SELECT book_uid FROM layer1_sources").fetchall()]
            for buid in books:
                pages = [
                    r[0]
                    for r in con.execute("SELECT page_no FROM layer2_raw_pages WHERE book_uid = ?", (buid,)).fetchall()
                ]
                for pno in pages:
                    self._rebuild_page_in_tx(con, buid, pno)
            con.commit()
            return len(books)
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            con.close()

    def purge_layer3_for_book(self, book_uid):
        """Completely remove all Layer 3 records for a book and restore exact raw Layer 2 text into Layer 4."""
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            con.execute("DELETE FROM layer3_patches WHERE book_uid = ?", (book_uid,))
            pages = [
                r[0]
                for r in con.execute("SELECT page_no FROM layer2_raw_pages WHERE book_uid = ?", (book_uid,)).fetchall()
            ]
            for pno in pages:
                self._rebuild_page_in_tx(con, book_uid, pno)
            con.commit()
            return len(pages)
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            con.close()

    def reserve_index_id(self, book_uid, master_max):
        """Reserve a stable ID even if another worker indexes a different book concurrently."""
        with self.checkpoint_writer() as con, con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT shamela_book_id FROM layer1_sources WHERE book_uid=?", (book_uid,)).fetchone()
            if not row:
                raise KeyError(book_uid)
            bid = row[0]
            if bid is None:
                local_max = con.execute("SELECT MAX(shamela_book_id) FROM layer1_sources").fetchone()[0]
                bid = max(self.CUSTOM_BOOK_ID_START, int(master_max) + 1, int(local_max or 0) + 1)
            con.execute("UPDATE layer1_sources SET sync_state='ready_unindexed', shamela_book_id=?, "
                        "updated_at=? WHERE book_uid=?", (bid, int(time.time()), book_uid))
            return bid

    def indexed_fingerprint(self, book_uid):
        con = self._connect(readonly=True)
        try:
            row = con.execute("SELECT fingerprint FROM native_index_state WHERE book_uid=?", (book_uid,)).fetchone()
            return row[0] if row else None
        finally:
            con.close()

    def mark_indexed(self, book_uid, book_id, linked_pdf, fingerprint):
        with self.checkpoint_writer() as con, con:
            con.execute("BEGIN IMMEDIATE")
            con.execute("INSERT OR REPLACE INTO native_index_state VALUES (?, ?)", (book_uid, fingerprint))
            con.execute("UPDATE layer1_sources SET sync_state='indexed', shamela_book_id=?, "
                        "shamela_pdf_rel=COALESCE(?,shamela_pdf_rel), updated_at=? WHERE book_uid=?",
                        (book_id, linked_pdf, int(time.time()), book_uid))

    def iter_rendered_text(self, book_uid):
        con = self._connect(readonly=True)
        try:
            for row in con.execute(
                "SELECT rendered_full_text FROM layer4_rendered_pages WHERE book_uid = ? ORDER BY page_no",
                (book_uid,),
            ):
                yield row[0]
        finally:
            con.close()

    def get_rendered_pages(self, book_uid):
        con = self._connect(readonly=True)
        try:
            rows = con.execute(
                "SELECT * FROM layer4_rendered_pages WHERE book_uid = ? ORDER BY page_no",
                (book_uid,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()

    def get_raw_page(self, book_uid, page_no):
        con = self._connect(readonly=True)
        try:
            row = con.execute(
                "SELECT * FROM layer2_raw_pages WHERE book_uid = ? AND page_no = ?",
                (book_uid, int(page_no)),
            ).fetchone()
            return dict(row) if row else None
        finally:
            con.close()

    def list_patches(self, book_uid, status_filter=None):
        con = self._connect(readonly=True)
        try:
            if status_filter:
                rows = con.execute(
                    "SELECT * FROM layer3_patches WHERE book_uid = ? AND status = ? ORDER BY page_no, char_start",
                    (book_uid, status_filter),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM layer3_patches WHERE book_uid = ? ORDER BY page_no, char_start",
                    (book_uid,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()

    def save_toc_entries(self, book_uid, entries):
        con = self._connect(readonly=False)
        try:
            con.execute("BEGIN IMMEDIATE")
            con.execute("DELETE FROM book_toc_entries WHERE book_uid = ?", (book_uid,))
            for idx, item in enumerate(entries, 1):
                con.execute(
                    "INSERT INTO book_toc_entries (book_uid, entry_order, page_no, parent_order, title_text) VALUES (?, ?, ?, ?, ?)",
                    (book_uid, idx, int(item["page_no"]), int(item.get("parent_order", 0)), item["title_text"]),
                )
            con.commit()
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            con.close()

    def get_toc_entries(self, book_uid):
        con = self._connect(readonly=True)
        try:
            rows = con.execute(
                "SELECT * FROM book_toc_entries WHERE book_uid = ? ORDER BY entry_order",
                (book_uid,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()

    def export_layer4_txt(self, book_uid, out_txt_path, use_raw_layer2=False, omit_skipped_manuscripts=True):
        con = self._connect(readonly=True)
        try:
            if use_raw_layer2:
                rows = con.execute(
                    "SELECT page_no, method, raw_full_text AS txt FROM layer2_raw_pages WHERE book_uid = ? ORDER BY page_no",
                    (book_uid,),
                )
            else:
                rows = con.execute(
                    "SELECT l4.page_no, COALESCE(l2.method, 'ocr') AS method, l4.rendered_full_text AS txt "
                    "FROM layer4_rendered_pages l4 "
                    "LEFT JOIN layer2_raw_pages l2 ON l2.book_uid = l4.book_uid AND l2.page_no = l4.page_no "
                    "WHERE l4.book_uid = ? ORDER BY l4.page_no",
                    (book_uid,),
                )
            # Stream rows to a sibling file so a failed write never truncates an existing export.
            target = os.path.abspath(str(out_txt_path))
            count = 0
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                                 dir=os.path.dirname(target), prefix=".shamela-") as f:
                    tmp = f.name
                    for r in rows:
                        if omit_skipped_manuscripts and r["method"] == "skipped_manuscript":
                            continue
                        if count:
                            f.write("\n\n")
                        f.write(r["txt"])
                        count += 1
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, target)
                tmp = None
            finally:
                if tmp and os.path.isfile(tmp):
                    os.unlink(tmp)
            return count
        finally:
            con.close()

    def get_book_layer_summary(self, book_uid):
        con = self._connect(readonly=True)
        try:
            src = con.execute("SELECT * FROM layer1_sources WHERE book_uid = ?", (book_uid,)).fetchone()
            l2_cnt = con.execute("SELECT COUNT(*) FROM layer2_raw_pages WHERE book_uid = ?", (book_uid,)).fetchone()[0]
            l4_cnt = con.execute("SELECT COUNT(*) FROM layer4_rendered_pages WHERE book_uid = ?", (book_uid,)).fetchone()[0]
            ms_cnt = con.execute(
                "SELECT COUNT(*) FROM layer2_raw_pages WHERE book_uid = ? AND method = 'skipped_manuscript'",
                (book_uid,),
            ).fetchone()[0]
            patch_counts = dict(
                con.execute(
                    "SELECT status, COUNT(*) FROM layer3_patches WHERE book_uid = ? GROUP BY status",
                    (book_uid,),
                ).fetchall()
            )
            return {
                "book_uid": book_uid,
                "shamela_book_id": src["shamela_book_id"] if src else None,
                "layer3_enabled": self.is_layer3_active(con, book_uid),
                "layer2_pages": l2_cnt,
                "layer4_pages": l4_cnt,
                "skipped_manuscript_pages": int(ms_cnt or 0),
                "patches": patch_counts,
            }
        finally:
            con.close()

    def list_custom_books(self, include_conversion_only=False):
        con = self._connect(readonly=True)
        try:
            if include_conversion_only:
                rows = con.execute("SELECT * FROM layer1_sources ORDER BY created_at DESC").fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM layer1_sources WHERE source_type != 'pdf_to_txt_only' ORDER BY created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()
