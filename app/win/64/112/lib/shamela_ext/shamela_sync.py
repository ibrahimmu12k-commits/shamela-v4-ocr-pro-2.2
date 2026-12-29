# -*- coding: utf-8 -*-
"""Atomic Native Synchronization of Custom Books with Al-Maktaba Al-Shamela v4.

Uses Shamela's native SQLite schemas (master.db, database/book/<xxx>/<id>.db),
native PDF linking (pdf_links, CoreDb.pdfFiles), and native in-process JVM
Lucene 10.6.1 indexing (engine.Importer, engine.Book, AlKhalil-Analyzer) without
altering any original database schema or search algorithm.
"""
from __future__ import print_function

from contextlib import closing, contextmanager
import hashlib
import json
import traceback
import os
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from shamela_ext.catalog_guard import CUSTOM_ID_FLOOR
from shamela_ext.layers_store import LayersStore, sha256_file

_SYNC_LOCK = threading.RLock()


def get_shamela_home():
    import across
    home = getattr(across.Across, "home_directory", None)
    if home:
        return home
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", ".."))


def get_ext_db_path(home_dir=None):
    home = home_dir or get_shamela_home()
    return os.path.join(home, "database", "user", "custom_books_ext.db")


def get_layers_store(home_dir=None):
    home = home_dir or get_shamela_home()
    db_path = get_ext_db_path(home)
    vault_dir = os.path.join(home, "database", "user", "custom_vault")
    return LayersStore(db_path, vault_dir=vault_dir)


def get_categories():
    """Return official Shamela categories [(category_id, category_name), ...]."""
    import dbmanager
    core = dbmanager.CoreDb()
    rows = core.cur.execute(
        "SELECT category_id, category_name FROM category ORDER BY category_order, category_id"
    ).fetchall()
    return [(int(r[0]), r[1]) for r in rows]


def _check_sqlite_quick(db_path):
    if not os.path.isfile(db_path):
        return True
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=15.0)
    try:
        res = con.execute("PRAGMA quick_check(1)").fetchone()
        return bool(res and res[0] == "ok")
    finally:
        con.close()


def _snapshot_master_db(home_dir):
    master_path = os.path.join(home_dir, "database", "master.db")
    if not os.path.isfile(master_path):
        return None
    bdir = os.path.join(home_dir, "database", "user", "backups")
    if not os.path.isdir(bdir):
        os.makedirs(bdir)
    dst = os.path.join(bdir, "master_pre_custom_sync.db")
    uri = Path(master_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=15.0)) as src_con, \
            closing(sqlite3.connect(dst, timeout=15.0)) as dst_con:
        src_con.backup(dst_con, pages=256)
        if dst_con.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok":
            raise RuntimeError("تعذر التحقق من سلامة نقطة الاستعادة")
    return dst


def _write_book_sqlite_atomic(book_db_path, rendered_pages, toc_entries, has_pdf):
    """Create database/book/<xxx>/<book_id>.db atomically and verify PRAGMA integrity_check."""
    parent = os.path.dirname(book_db_path)
    os.makedirs(parent, exist_ok=True)
    tmp_path = str(book_db_path) + ".tmp-" + uuid.uuid4().hex
    try:
        _write_book_file(tmp_path, book_db_path, rendered_pages, toc_entries, has_pdf)
    finally:
        if os.path.isfile(tmp_path):
            os.unlink(tmp_path)


def _write_book_file(tmp_path, book_db_path, rendered_pages, toc_entries, has_pdf):
    con = sqlite3.connect(tmp_path)
    try:
        con.execute("PRAGMA journal_mode = DELETE")
        con.execute("PRAGMA synchronous = FULL")
        con.execute("BEGIN")
        con.execute(
            "CREATE TABLE page (id INTEGER PRIMARY KEY, part TEXT, page INTEGER, number INTEGER, services TEXT)"
        )
        con.execute("CREATE TABLE title (id INTEGER PRIMARY KEY, page INTEGER, parent INTEGER)")

        for p in rendered_pages:
            pno = int(p["page_no"])
            part = str(p.get("part_label") or "1")
            raw_lbl = str(p.get("printed_label") or pno).strip()
            printed_int = int(raw_lbl) if raw_lbl.isdigit() else pno
            pdf_pno = p.get("pdf_page_no")
            services = None
            if has_pdf and pdf_pno:
                services = json.dumps({"pdf_page": int(pdf_pno)})
            con.execute(
                "INSERT INTO page (id, part, page, number, services) VALUES (?, ?, ?, ?, ?)",
                (pno, part, printed_int, pno, services),
            )

        for t in (toc_entries or []):
            tid = int(t["entry_order"])
            tpage = int(t["page_no"])
            tparent = int(t.get("parent_order") or 0)
            con.execute(
                "INSERT INTO title (id, page, parent) VALUES (?, ?, ?)",
                (tid, tpage, tparent),
            )
        con.execute("CREATE INDEX part on page (part)")
        con.execute("CREATE INDEX page_id on page (page)")
        con.execute("CREATE INDEX number on page (number)")
        con.execute("CREATE INDEX parent on title (parent)")
        con.execute("CREATE INDEX correspond on title (page)")

        con.commit()
        chk = con.execute("PRAGMA integrity_check(1)").fetchone()
        if not chk or chk[0] != "ok":
            raise RuntimeError("فشل فحص سلامة قاعدة الكتاب المنشأة")
    finally:
        con.close()

    # Never replace a live SQLite file underneath its WAL or an open reader.
    if not os.path.exists(book_db_path):
        os.replace(tmp_path, book_db_path)
    else:
        with closing(sqlite3.connect(tmp_path)) as source, \
                closing(sqlite3.connect(book_db_path, timeout=15)) as target:
            deadline = time.monotonic() + 30

            def check_timeout(status, remaining, total):
                if status in (5, 6) and time.monotonic() >= deadline:
                    raise TimeoutError("انتهت مهلة تحديث قاعدة الكتاب")

            source.backup(target, pages=256, progress=check_timeout)


def _index_fingerprint(src, pages, toc):
    """Match the native page, title, author and catalog inputs, including boundaries."""
    digest = hashlib.sha256()

    def feed(values):
        digest.update(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")

    feed([src.get(k) for k in ("book_title", "edition_label", "author_name", "author_death",
                              "category_id", "source_type", "pdf_sha256", "txt_sha256")])
    for page in pages:
        feed([page[k] for k in ("page_no", "part_label", "printed_label", "pdf_page_no",
                                "rendered_body", "rendered_foot")])
    for item in toc:
        feed([item[k] for k in ("entry_order", "page_no", "parent_order", "title_text")])
    return digest.hexdigest()


def _resolve_or_allocate_author(core, author_name, author_death=None):
    """Find matching author or allocate a new custom author_id >= 900,000,001."""
    clean_name = (author_name or "").strip()
    if not clean_name:
        clean_name = "مؤلف غير محدد"
    row = core.cur.execute(
        "SELECT author_id, author_name, death_number FROM author WHERE author_name = ? LIMIT 1",
        (clean_name,),
    ).fetchone()
    if row:
        return int(row[0]), row[1], int(row[2] if row[2] is not None else 99999), False

    max_row = core.cur.execute(
        "SELECT COALESCE(MAX(author_id), 0) FROM author WHERE author_id >= ?",
        (CUSTOM_ID_FLOOR,),
    ).fetchone()
    new_aid = max(CUSTOM_ID_FLOOR + 1, int(max_row[0] or 0) + 1)
    death_num = int(author_death) if (author_death is not None and str(author_death).strip().isdigit()) else 99999
    death_txt = ("{} هـ".format(death_num) if death_num < 90000 else "")
    return new_aid, clean_name, death_num, (death_txt, True)


def refresh_shamela_ui_caches():
    """Clear Shamela in-memory caches and refresh open UI panels seamlessly."""
    import across
    import cache
    import pagetextcache

    for _c in (
        pagetextcache.page_text_cache,
        cache.BookCache,
        cache.AuthorCache,
        getattr(cache, "AuthorNames", None),
        getattr(cache, "Hints", None),
    ):
        if _c is not None and hasattr(_c, "clear"):
            try:
                _c.clear()
            except Exception:
                pass
    try:
        if getattr(across.Across, "app", None) is not None:
            across.Across.app.reinstallWindows()
    except Exception:
        pass


class _IndexPages:
    """Repeatable, ordered scans over one WAL snapshot without retaining the book's text."""

    def __init__(self, con, uid):
        self.con = con
        self.uid = uid
        self.count, self.first, self.last = con.execute(
            "SELECT COUNT(*),MIN(page_no),MAX(page_no) FROM layer4_rendered_pages WHERE book_uid=?",
            (uid,)).fetchone()

    def __len__(self):
        return self.count

    def __iter__(self):
        for row in self.con.execute(
            "SELECT page_no, part_label, printed_label, pdf_page_no, rendered_body, rendered_foot "
            "FROM layer4_rendered_pages WHERE book_uid=? ORDER BY page_no", (self.uid,)
        ):
            yield dict(row)


@contextmanager
def _index_snapshot(book_uid):
    store = get_layers_store()
    src = store.get_layer1_source(book_uid)
    if not src:
        raise ValueError("بيانات الكتاب غير موجودة في مخزن الطبقات")
    with closing(store._connect(readonly=True)) as con:
        if not con.execute("SELECT 1 FROM layer4_rendered_pages WHERE book_uid=? LIMIT 1", (book_uid,)).fetchone():
            store.rebuild_layer4_book(book_uid, missing_only=True)
        con.execute("BEGIN")
        pages = _IndexPages(con, book_uid)
        expected = int(src.get("total_pages") or 0)
        if not pages or pages.first != 1 or pages.last != len(pages) or (expected and len(pages) != expected):
            raise ValueError("صفحات الكتاب غير مكتملة، استأنف التحويل قبل الفهرسة")
        toc = [dict(row) for row in con.execute(
            "SELECT entry_order, page_no, parent_order, title_text FROM book_toc_entries "
            "WHERE book_uid=? ORDER BY entry_order", (book_uid,))]
        yield store, src, pages, toc


def sync_book_to_shamela(book_uid, progress_cb=None, snapshot_master=True, refresh_ui=True):
    """Synchronize one book. Mark it indexed only after SQLite and Lucene both succeed."""
    import dbmanager
    import dirs
    import engine
    import masterdb

    with _SYNC_LOCK, _index_snapshot(book_uid) as snapshot:
        store, src, rendered_pages, toc_entries = snapshot
        home = get_shamela_home()
        master_path = dirs.masterDbPath()
        fingerprint = _index_fingerprint(src, rendered_pages, toc_entries)
        core = dbmanager.CoreDb()
        existing_book_id = src.get("shamela_book_id")
        if existing_book_id:
            bid = int(existing_book_id)
            row = core.cur.execute("SELECT major_ondisk,meta_data FROM book WHERE book_id=?", (bid,)).fetchone()
            if row and json.loads(row[1] or "{}").get("book_uid") != book_uid:
                raise ValueError("رقم الكتاب مستخدم في سجل آخر")
            link = src.get("shamela_pdf_rel")
            if (row and row[0] and src["sync_state"] == "indexed"
                    and store.indexed_fingerprint(book_uid) == fingerprint
                    and os.path.isfile(dirs.bookPath(bid))
                    and (not src.get("pdf_sha256") or (link and os.path.isfile(link)
                                                       and sha256_file(link) == src["pdf_sha256"]))):
                if progress_cb:
                    progress_cb(100, "لم يتغير محتوى الكتاب أو فهرسه")
                return bid
        if not _check_sqlite_quick(master_path):
            raise RuntimeError("فشل فحص السلامة المسبق لقاعدة master.db")

        if snapshot_master:
            if progress_cb:
                progress_cb(5, "إنشاء نقطة استعادة لقاعدة البيانات...")
            _snapshot_master_db(home)

        # Reserve the ID before external commits. A retry always targets this ID.
        max_master = core.cur.execute("SELECT COALESCE(MAX(book_id), 0) FROM book").fetchone()[0]
        book_id = store.reserve_index_id(book_uid, max_master)
        has_pdf = bool(src.get("vault_pdf_path") and os.path.isfile(src["vault_pdf_path"]))
        pdf_size = int(src["pdf_size_bytes"] or os.path.getsize(src["vault_pdf_path"])) if has_pdf else 0
        pdf_filename = "{}.pdf".format(book_id)
        pdf_links_json = (
            json.dumps({"files": [pdf_filename], "size": pdf_size}, ensure_ascii=False) if has_pdf else None
        )

        # Build distinct display title when edition_label is specified so distinct editions never collide
        base_title = src["book_title"].strip()
        edition_label = (src.get("edition_label") or "").strip()
        display_title = (
            "{} ({})".format(base_title, edition_label)
            if edition_label and edition_label not in base_title
            else base_title
        )

        meta_obj = {
            "custom_ext": True,
            "book_uid": book_uid,
            "source_type": src["source_type"],
        }
        if edition_label:
            meta_obj["edition"] = edition_label
        if src.get("pdf_sha256"):
            meta_obj["pdf_sha256"] = src["pdf_sha256"]
        if src.get("txt_sha256"):
            meta_obj["txt_sha256"] = src["txt_sha256"]
        meta_json = json.dumps(meta_obj, ensure_ascii=False)

        if progress_cb:
            progress_cb(15, "كتابة قاعدة صفحات الكتاب...")
        book_db_path = dirs.bookPath(book_id)
        _write_book_sqlite_atomic(book_db_path, rendered_pages, toc_entries, has_pdf)

        if progress_cb:
            progress_cb(30, "تسجيل الكتاب والمؤلف في master.db...")
        author_id, author_name, death_num, new_author_flag = _resolve_or_allocate_author(
            core, src.get("author_name"), src.get("author_death")
        )
        is_new_author = isinstance(new_author_flag, tuple)
        death_txt = new_author_flag[0] if is_new_author else ""

        cat_id = int(src.get("category_id") or 39)
        cat_exists = core.cur.execute("SELECT 1 FROM category WHERE category_id = ?", (cat_id,)).fetchone()
        if not cat_exists:
            fallback_cat = core.cur.execute("SELECT category_id FROM category ORDER BY category_order DESC LIMIT 1").fetchone()
            cat_id = int(fallback_cat[0]) if fallback_cat else 1

        with masterdb.safeJournal(core.db):
            core.cur.execute("PRAGMA busy_timeout = 15000")
            core.cur.execute("BEGIN IMMEDIATE")
            try:
                if is_new_author:
                    core.cur.execute(
                        "INSERT OR REPLACE INTO author (author_id, author_name, death_number, death_text, alpha) VALUES (?, ?, ?, ?, 1)",
                        (author_id, author_name, death_num, death_txt),
                    )
                core.cur.execute(
                    """
                    INSERT OR REPLACE INTO book (
                        book_id, book_name, book_category, book_type, book_date,
                        authors, main_author, printed, group_id, hidden,
                        major_online, minor_online, major_ondisk, minor_ondisk,
                        pdf_links, pdf_ondisk, pdf_online, cover_ondisk, cover_online,
                        meta_data, parent, alpha, group_order, book_up
                    ) VALUES (?, ?, ?, 1, ?, ?, ?, 1, ?, 0, 1, 0, 1, 0, ?, ?, ?, NULL, NULL, ?, NULL, 1, 1, 0)
                    """,
                    (
                        book_id,
                        display_title,
                        cat_id,
                        death_num,
                        str(author_id),
                        author_id,
                        book_id,
                        pdf_links_json,
                        1 if has_pdf else None,
                        1 if has_pdf else None,
                        meta_json,
                    ),
                )
                core.cur.execute("DELETE FROM author_book WHERE book_id = ?", (book_id,))
                core.cur.execute(
                    "INSERT INTO author_book (author_id, book_id) VALUES (?, ?)",
                    (author_id, book_id),
                )
                core.db.commit()
            except Exception:
                if core.db.in_transaction:
                    core.db.rollback()
                raise

        # Copy unmodified original PDF to exact path expected by CoreDb.pdfFiles(book_id)
        linked_pdf_path = None
        if has_pdf:
            pdf_entries = core.pdfFiles(book_id)
            if pdf_entries:
                linked_pdf_path = pdf_entries[0]["file"]
                os.makedirs(os.path.dirname(linked_pdf_path), exist_ok=True)
                if not os.path.isfile(linked_pdf_path) or sha256_file(linked_pdf_path) != src["pdf_sha256"]:
                    staged = str(linked_pdf_path) + ".tmp-" + uuid.uuid4().hex
                    try:
                        shutil.copyfile(src["vault_pdf_path"], staged)
                        if sha256_file(staged) != src["pdf_sha256"]:
                            raise RuntimeError("فشل التحقق من سلامة ملف PDF المرتبط بالمكتبة")
                        os.replace(staged, linked_pdf_path)
                    finally:
                        if os.path.isfile(staged):
                            os.unlink(staged)

        # Refresh Shamela alphabetical ordering & book_versions.jsonl
        try:
            core._alpha_authors = {author_id}
            core._alpha_books = {book_id}
            core.alpha(False)
            dbmanager._book_versions_dirty = True
            core.writeBookVersions(False)
        except Exception:
            traceback.print_exc()

        if progress_cb:
            progress_cb(50, "فهرسة الكتاب تدريجياً في محرك البحث الأصلي (Lucene)...")

        if is_new_author or (src["sync_state"] == "ready_unindexed" and author_id >= CUSTOM_ID_FLOOR):
            engine.Importer.addAuthor({
                "id": author_id,
                "name": author_name,
                "date": death_num,
                "biography": death_txt or author_name,
            })
            engine.Importer.commitAuthors()

        biblio_card = "الكتاب: {}\nالمؤلف: {}".format(display_title, author_name)
        if edition_label:
            biblio_card += "\nالطبعة: {}".format(edition_label)
        biblio_card += "\nعدد الصفحات: {}".format(len(rendered_pages))

        engine.Importer.addBook(
            {
                "id": book_id,
                "name": display_title,
                "author_names": author_name,
                "bibliography": biblio_card,
                "hint": edition_label or "",
                "date": death_num,
                "author": author_id,
                "book_up": 0,
                "group": book_id,
                "group_order": 1,
            },
            False,
        )
        engine.Importer.commitBookMeta()

        # Remove any stale pages/titles for this book_id before incremental update
        engine.deleteBooks([book_id])

        lucene_book = engine.Book(book_id)
        total_p = len(rendered_pages)
        for i, p in enumerate(rendered_pages, 1):
            pno = int(p["page_no"])
            content = {}
            if p["rendered_body"]:
                content["body"] = p["rendered_body"]
            if p["rendered_foot"]:
                content["foot"] = p["rendered_foot"]
            if not content:
                content["body"] = " "
            lucene_book.updatePage(pno, content)
            if progress_cb and (i % 20 == 0 or i == total_p):
                pct = 50 + int(42 * i / max(1, total_p))
                progress_cb(pct, "فهرسة الصفحة {} من {}...".format(i, total_p))

        for t in (toc_entries or []):
            lucene_book.updateTitle(
                int(t["entry_order"]),
                {"body": t["title_text"], "parent": int(t.get("parent_order") or 0)},
            )

        lucene_book.commitBook()
        engine.Importer.commitBooks()

        if not _check_sqlite_quick(master_path) or not _check_sqlite_quick(book_db_path):
            raise RuntimeError("فشل فحص السلامة اللاحق لقاعدة البيانات")

        store.mark_indexed(book_uid, book_id, str(linked_pdf_path) if linked_pdf_path else None, fingerprint)
        if refresh_ui:
            refresh_shamela_ui_caches()
        if progress_cb:
            progress_cb(100, "اكتملت إضافة الكتاب وفهرسته بنجاح (رقم الكتاب: {}).".format(book_id))
        return book_id


def resync_book_after_layer3_change(book_uid, progress_cb=None):
    """Re-index Layer 4 text into Shamela after Layer 3 patch approval, undo, or full disablement (no OCR re-run!)."""
    store = get_layers_store()
    src = store.get_layer1_source(book_uid)
    if not src:
        raise ValueError("الكتاب غير موجود")
    if not src.get("shamela_book_id"):
        # Conversion-only book (PDF->TXT): Layer 4 is already rebuilt in LayersStore
        return None
    return sync_book_to_shamela(book_uid, progress_cb=progress_cb)


def delete_custom_book(book_id):
    """Completely remove a user-added custom book from Shamela DB, Lucene, files, and LayersStore.

    Refuses to delete official Shamela books (only allows book_id >= CUSTOM_ID_FLOOR,
    entries present in layer1_sources, or rows carrying custom_ext metadata).
    """
    import across
    import cache
    import dbmanager
    import dirs
    import engine
    import masterdb
    import pagetextcache

    bid = int(book_id)
    with _SYNC_LOCK:
        home = get_shamela_home()
        core = dbmanager.CoreDb()

        # Verify this is genuinely a custom/added book before deleting anything
        row = core.cur.execute(
            "SELECT book_id, book_name, meta_data FROM book WHERE book_id = ?",
            (bid,),
        ).fetchone()
        meta_str = (row[2] or "") if row else ""
        is_custom_in_master = bool(bid >= CUSTOM_ID_FLOOR or '"custom_ext"' in meta_str)

        ext_db = get_ext_db_path(home)
        l1_rows = []
        if ext_db and os.path.isfile(ext_db):
            con = sqlite3.connect(ext_db, timeout=15.0)
            try:
                l1_rows = con.execute(
                    "SELECT book_uid, vault_pdf_path, vault_txt_path, shamela_pdf_rel "
                    "FROM layer1_sources WHERE shamela_book_id = ?",
                    (bid,),
                ).fetchall()
            finally:
                con.close()

        if not is_custom_in_master and not l1_rows:
            raise ValueError("هذا الكتاب ليس من الكتب المضافة ولا يمكن حذفه من هذه الخانة: {}".format(bid))

        # Gather linked PDF paths before removing the book row from master.db
        pdf_paths = set()
        pdf_root = os.path.normcase(os.path.abspath(os.path.join(home, "pdf")))
        try:
            for entry in (core.pdfFiles(bid) or []):
                f = entry.get("file") if isinstance(entry, dict) else None
                if f:
                    pdf_paths.add(os.path.abspath(f))
        except Exception:
            pass
        for _uid, _vpdf, _vtxt, rel_pdf in l1_rows:
            if rel_pdf:
                pdf_paths.add(os.path.abspath(rel_pdf))

        # 1. Remove from Shamela's Lucene index
        try:
            engine.deleteBooks([bid])
        except Exception:
            pass

        # 2. Remove from master.db atomically
        with masterdb.safeJournal(core.db):
            core.cur.execute("PRAGMA busy_timeout = 15000")
            core.cur.execute("BEGIN IMMEDIATE")
            try:
                core.cur.execute("DELETE FROM author_book WHERE book_id = ?", (bid,))
                core.cur.execute("DELETE FROM book WHERE book_id = ?", (bid,))
                core.db.commit()
            except Exception:
                if core.db.in_transaction:
                    core.db.rollback()
                raise

        try:
            dbmanager._book_versions_dirty = True
            core.writeBookVersions(False)
        except Exception:
            pass

        # 3. Remove book SQLite file
        try:
            book_db_path = dirs.bookPath(bid)
            if book_db_path and os.path.isfile(book_db_path):
                os.remove(book_db_path)
        except Exception:
            pass

        # 4. Remove linked PDF files inside Shamela's pdf/ directory
        for p in pdf_paths:
            try:
                np = os.path.normcase(os.path.abspath(p))
                if (np == pdf_root or np.startswith(pdf_root + os.sep)) and os.path.isfile(p):
                    os.remove(p)
            except Exception:
                pass

        # 5. Remove from custom_books_ext.db (cascades to jobs/layers) & custom_vault
        vault_root = os.path.normcase(os.path.abspath(os.path.join(home, "database", "user", "custom_vault")))
        for _uid, vpdf, vtxt, _rel_pdf in l1_rows:
            for vp in (vpdf, vtxt):
                if not vp:
                    continue
                try:
                    nvp = os.path.normcase(os.path.abspath(vp))
                    if (nvp == vault_root or nvp.startswith(vault_root + os.sep)) and os.path.isfile(vp):
                        os.remove(vp)
                except Exception:
                    pass

        if ext_db and os.path.isfile(ext_db) and l1_rows:
            con = sqlite3.connect(ext_db, timeout=15.0)
            try:
                con.execute("PRAGMA foreign_keys = ON")
                con.execute("PRAGMA busy_timeout = 15000")
                con.execute("DELETE FROM layer1_sources WHERE shamela_book_id = ?", (bid,))
                con.commit()
            finally:
                con.close()

        # 6. Clear in-memory caches & refresh Shamela UI
        for _c in (
            pagetextcache.page_text_cache,
            cache.BookCache,
            cache.AuthorCache,
            getattr(cache, "AuthorNames", None),
            getattr(cache, "Hints", None),
        ):
            if _c is not None and hasattr(_c, "clear"):
                try:
                    _c.clear()
                except Exception:
                    pass
        try:
            if getattr(across.Across, "app", None) is not None:
                across.Across.app.reinstallWindows()
        except Exception:
            pass
        return True


def reconcile_indexed_books_on_startup():
    """Ensure any previously indexed custom books remain registered in master.db after Shamela updates."""
    try:
        import dbmanager
        store = get_layers_store()
        con = store._connect(readonly=True)
        try:
            indexed = {bid: (uid, state) for bid, uid, state in con.execute(
                "SELECT shamela_book_id, book_uid, sync_state FROM layer1_sources "
                "WHERE sync_state IN ('indexed','ready_unindexed') AND shamela_book_id IS NOT NULL "
                "AND source_type != 'pdf_to_txt_only'"
            )}
        finally:
            con.close()
        if not indexed:
            return
        core = dbmanager.CoreDb()
        ids = list(indexed)
        for i in range(0, len(ids), 400):
            group = ids[i:i + 400]
            query = ("SELECT book_id FROM book WHERE major_ondisk > 0 AND book_id IN (" +
                     ",".join("?" for _ in group) + ")")
            ready = {r[0] for r in core.cur.execute(query, group).fetchall()}
            for bid in group:
                uid, state = indexed[bid]
                if bid not in ready or state == "ready_unindexed":
                    try:
                        sync_book_to_shamela(uid)
                    except Exception:
                        traceback.print_exc()
    except Exception:
        traceback.print_exc()
