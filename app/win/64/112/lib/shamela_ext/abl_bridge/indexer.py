# -*- coding: utf-8 -*-
"""In-Process Native Shamela v4 Lucene 10.6.1 Indexer & Book Finalizer for Ahlulbayt Books.

Compatible with Shamela's embedded Python 3.7 + JPype JVM runtime.
"""
from __future__ import print_function

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import uuid

from shamela_ext import shamela_sync


def get_db_root():
    return Path(shamela_sync.get_shamela_home()) / "database"


def get_bridge_db_path():
    return get_db_root() / "abl" / "bridge.db"


def get_worker_python_and_script():
    home = Path(shamela_sync.get_shamela_home())
    py = home / "ext_runtime" / "python" / "python.exe"
    script = home / "ext_runtime" / "src" / "abl_worker.py"
    return str(py), str(script)


def _atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".{}.tmp-{}".format(path.name, uuid.uuid4().hex))
    data = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    try:
        with open(str(tmp), "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            try:
                os.remove(str(tmp))
            except OSError:
                pass


def _read_json(path):
    with open(str(path), "rb") as f:
        return json.loads(f.read().decode("utf-8-sig"))


def get_counts_summary():
    """Return (total_works, installed_works, pending_works, total_volumes)."""
    bpath = get_bridge_db_path()
    if not bpath.is_file():
        return (0, 0, 0, 0)
    uri = bpath.resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=10.0)
    try:
        row = con.execute(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN installed > 0 THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(volumes_count), 0) FROM works"
        ).fetchone()
        total = int(row[0] or 0)
        inst = int(row[1] or 0)
        vols = int(row[2] or 0)
        return (total, inst, max(0, total - inst), vols)
    finally:
        con.close()


def _format_work_biblio_card(wrow):
    (
        title,
        authors_txt,
        era_txt,
        researchers_txt,
        edition_txt,
        publisher_txt,
        print_year,
        category_txt,
        vols_lbl,
        total_pages,
        installed,
    ) = wrow
    fields = [
        ("الكتاب", title),
        ("المؤلف", authors_txt),
        ("الوفاة أو العصر", era_txt),
        ("المحقق", researchers_txt),
        ("الطبعة", edition_txt),
        ("المجلدات / الأجزاء", vols_lbl),
        ("التصنيف", category_txt),
        ("الناشر", publisher_txt),
        ("سنة الطبع", print_year),
        ("عدد الصفحات", total_pages if total_pages else ""),
        ("الحالة", "منصّب في المكتبة" if installed else "متاح للتنزيل"),
    ]
    lines = ["{}: {}".format(k, v) for k, v in fields if v and str(v).strip() and str(v).strip() != "—"]
    hint_parts = [x for x in (edition_txt, vols_lbl) if x and str(x).strip()]
    return "\n".join(lines), " • ".join(hint_parts)


def build_initial_lucene_catalog(progress_cb=None, stop_fn=None):
    """Index all authors, unified book metadata, pre-installed Ahlulbayt books, and personal books."""
    import engine

    db_root = get_db_root()
    idx_cfg = db_root / "abl" / "index.json"
    if not idx_cfg.is_file():
        return True
    state = _read_json(idx_cfg)
    if state.get("complete"):
        return True

    if stop_fn is None:
        stop_fn = lambda: False

    with shamela_sync._SYNC_LOCK:
        m_uri = (db_root / "master.db").resolve().as_uri() + "?mode=ro"
        b_uri = (db_root / "abl" / "bridge.db").resolve().as_uri() + "?mode=ro"
        mcon = sqlite3.connect(m_uri, uri=True, timeout=30.0)
        bcon = sqlite3.connect(b_uri, uri=True, timeout=30.0)
        try:
            authors = mcon.execute(
                "SELECT author_id, author_name, death_number, death_text FROM author ORDER BY author_id"
            ).fetchall()
            books = mcon.execute(
                "SELECT book_id, book_name, book_date, main_author, major_ondisk, group_order, meta_data "
                "FROM book ORDER BY book_id"
            ).fetchall()
            author_names = {int(r[0]): (r[1] or "") for r in authors}
            works_map = {
                int(r[0]): r[1:]
                for r in bcon.execute(
                    "SELECT bid, title, authors_text, era_text, researchers_text, edition_text, "
                    "publisher_text, print_year, category_text, volumes_label, total_pages, installed "
                    "FROM works"
                )
            }
        finally:
            bcon.close()
            mcon.close()

        importer = engine.Importer
        total_steps = len(authors) + len(books)
        done_authors = int(state.get("authors") or 0)
        done_books = int(state.get("books") or 0)

        for start in range(done_authors, len(authors), 300):
            if stop_fn():
                return False
            batch = authors[start : start + 300]
            for aid, aname, dnum, dtxt in batch:
                importer.addAuthor({
                    "id": int(aid),
                    "name": aname or "مؤلف غير محدد",
                    "date": int(dnum or 99999),
                    "biography": dtxt or aname or "",
                })
            importer.commitAuthors()
            state["authors"] = start + len(batch)
            _atomic_write_json(idx_cfg, state)
            if progress_cb:
                progress_cb(state["authors"], total_steps)

        staging_dir = db_root / "abl" / "staging"
        ext_db = db_root / "user" / "custom_books_ext.db"

        for start in range(done_books, len(books), 250):
            if stop_fn():
                return False
            batch = books[start : start + 250]
            ondisk_items = []
            for bid, bname, bdate, main_aid, on_disk, gorder, meta_raw in batch:
                bid = int(bid)
                aname = author_names.get(int(main_aid or 0), "")
                biblio = "{}\n{}".format(bname, aname).strip()
                hint = ""
                if bid in works_map:
                    wrow = works_map[bid]
                    aname = wrow[1] or aname
                    biblio, hint = _format_work_biblio_card(wrow)
                importer.addBook(
                    {
                        "id": bid,
                        "name": bname,
                        "author_names": aname,
                        "bibliography": biblio,
                        "hint": hint,
                        "date": int(bdate or 99999),
                        "author": int(main_aid or 0),
                        "book_up": 0,
                        "group": bid,
                        "group_order": int(gorder or 1),
                    },
                    False,
                )
                if int(on_disk or 0) > 0:
                    ondisk_items.append((bid, meta_raw or ""))
            importer.commitBookMeta()

            for bid, meta_raw in ondisk_items:
                st_db = staging_dir / "{}.db".format(bid)
                pages = []
                titles = []
                if st_db.is_file():
                    scon = sqlite3.connect(st_db.resolve().as_uri() + "?mode=ro", uri=True)
                    try:
                        pages = scon.execute("SELECT n, body, foot FROM pages ORDER BY n").fetchall()
                        titles = scon.execute("SELECT id, parent, title FROM toc ORDER BY id").fetchall()
                    finally:
                        scon.close()
                elif ext_db.is_file():
                    try:
                        uid = json.loads(meta_raw).get("book_uid")
                    except Exception:
                        uid = None
                    if uid:
                        lcon = sqlite3.connect(ext_db.resolve().as_uri() + "?mode=ro", uri=True)
                        try:
                            pages = lcon.execute(
                                "SELECT page_no, rendered_body, rendered_foot FROM layer4_rendered_pages "
                                "WHERE book_uid = ? ORDER BY page_no",
                                (uid,),
                            ).fetchall()
                            titles = lcon.execute(
                                "SELECT entry_order, parent_order, title_text FROM book_toc_entries "
                                "WHERE book_uid = ? ORDER BY entry_order",
                                (uid,),
                            ).fetchall()
                        finally:
                            lcon.close()

                if pages:
                    engine.deleteBooks([bid])
                    lbook = engine.Book(bid)
                    for pno, body, foot in pages:
                        content = {}
                        if body:
                            content["body"] = body
                        if foot:
                            content["foot"] = foot
                        if not content:
                            content["body"] = " "
                        lbook.updatePage(int(pno), content)
                    for tid, tparent, ttitle in titles:
                        lbook.updateTitle(int(tid), {"body": ttitle, "parent": int(tparent or 0)})
                    lbook.commitBook()
                    importer.commitBooks()

                if st_db.is_file():
                    try:
                        os.remove(str(st_db))
                    except OSError:
                        pass

            state["books"] = start + len(batch)
            _atomic_write_json(idx_cfg, state)
            if progress_cb:
                progress_cb(len(authors) + state["books"], total_steps)

        state["complete"] = True
        _atomic_write_json(idx_cfg, state)
        return True


def finalize_downloaded_work(bid, staging_db_path, sids=None, refresh_ui=False):
    """Atomically index a newly downloaded unified book into Lucene and mark it installed in master.db & bridge.db."""
    import cache
    import dbmanager
    import dirs
    import engine
    import masterdb
    import pagetextcache

    bid = int(bid)
    st_path = Path(staging_db_path)
    if not st_path.is_file():
        raise RuntimeError("ملف التجهيز المرحلي للكتاب غير موجود: {}".format(st_path))

    book_sqlite = Path(dirs.bookPath(bid))
    if not book_sqlite.is_file():
        raise RuntimeError("قاعدة صفحات الكتاب غير موجودة: {}".format(book_sqlite))

    scon = sqlite3.connect(st_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15.0)
    try:
        pages = scon.execute("SELECT n, body, foot FROM pages ORDER BY n").fetchall()
        titles = scon.execute("SELECT id, parent, title FROM toc ORDER BY id").fetchall()
    finally:
        scon.close()

    if not pages:
        raise RuntimeError("لا توجد صفحات صالحة للفهرسة في الكتاب {}".format(bid))

    with shamela_sync._SYNC_LOCK:
        # 1. Verify page count matches database/book/<xxx>/<bid>.db
        pcon = sqlite3.connect(book_sqlite.resolve().as_uri() + "?mode=ro", uri=True, timeout=15.0)
        try:
            db_page_cnt = int(pcon.execute("SELECT COUNT(*) FROM page").fetchone()[0])
        finally:
            pcon.close()
        if db_page_cnt != len(pages):
            raise RuntimeError("عدم تطابق عدد الصفحات ({} مقابل {})".format(db_page_cnt, len(pages)))

        # 2. Index pages & TOC into Shamela's native Lucene 10.6.1
        engine.deleteBooks([bid])
        lbook = engine.Book(bid)
        for pno, body, foot in pages:
            content = {}
            if body:
                content["body"] = body
            if foot:
                content["foot"] = foot
            if not content:
                content["body"] = " "
            lbook.updatePage(int(pno), content)
        for tid, tparent, ttitle in titles:
            lbook.updateTitle(int(tid), {"body": ttitle, "parent": int(tparent or 0)})
        lbook.commitBook()
        engine.Importer.commitBooks()

        # 3. Mark installed in bridge.db first, then master.db + book_versions.jsonl
        bpath = get_bridge_db_path()
        bcon = sqlite3.connect(str(bpath), timeout=20.0)
        try:
            bcon.execute("PRAGMA busy_timeout = 15000")
            bcon.execute(
                "UPDATE works SET installed = 1, total_pages = ? WHERE bid = ?",
                (len(pages), bid),
            )
            wrow = bcon.execute(
                "SELECT title, authors_text, era_text, researchers_text, edition_text, "
                "publisher_text, print_year, category_text, volumes_label, total_pages, installed "
                "FROM works WHERE bid = ?",
                (bid,),
            ).fetchone()
            bcon.commit()
        finally:
            bcon.close()

        core = dbmanager.CoreDb()
        with masterdb.safeJournal(core.db):
            core.cur.execute("PRAGMA busy_timeout = 15000")
            core.cur.execute("BEGIN IMMEDIATE")
            try:
                core.cur.execute(
                    "UPDATE book SET major_ondisk = 1, minor_ondisk = 0 WHERE book_id = ?",
                    (bid,),
                )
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

        # Update bibliography card in Lucene BookMeta so status shows "منصّب في المكتبة"
        if wrow:
            try:
                mrow = core.cur.execute(
                    "SELECT book_name, book_date, main_author, group_order FROM book WHERE book_id = ?",
                    (bid,),
                ).fetchone()
                if mrow:
                    biblio, hint = _format_work_biblio_card(wrow)
                    engine.Importer.addBook(
                        {
                            "id": bid,
                            "name": mrow[0],
                            "author_names": wrow[1] or "",
                            "bibliography": biblio,
                            "hint": hint,
                            "date": int(mrow[1] or 99999),
                            "author": int(mrow[2] or 0),
                            "book_up": 0,
                            "group": bid,
                            "group_order": int(mrow[3] or 1),
                        },
                        False,
                    )
                    engine.Importer.commitBookMeta()
            except Exception:
                pass

        # Evict any cached "not on disk" entry for this book
        for _c in (pagetextcache.page_text_cache, cache.BookCache, getattr(cache, "Hints", None)):
            if _c is not None:
                if hasattr(_c, "pop"):
                    try:
                        _c.pop(bid, None)
                    except Exception:
                        pass
                elif hasattr(_c, "clear"):
                    try:
                        _c.clear()
                    except Exception:
                        pass

        if refresh_ui:
            shamela_sync.refresh_shamela_ui_caches()

    # 4. Clean staging DB and volume .zstd cache files for completed book
    try:
        os.remove(str(st_path))
    except OSError:
        pass

    if sids:
        cache_book_dir = get_db_root() / "abl" / "cache" / "book"
        for sid in sids:
            cp = cache_book_dir / "{}.zstd".format(int(sid))
            if cp.is_file():
                try:
                    os.remove(str(cp))
                except OSError:
                    pass

    return len(pages)
