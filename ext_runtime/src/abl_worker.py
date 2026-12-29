# -*- coding: utf-8 -*-
"""Ahlulbayt Library (ABLibrary v4) Unified Multi-Volume Catalog Builder & Online Downloader.

Runs in the portable ext_runtime (Python 3.12 + zstandard).
Provides:
  1. build-catalog : Purges old Shamela (<500,000) books, preserves user personal books (>=500,000),
                     unifies multi-volume ABLibrary works into single unified Shamela books,
                     populates database/abl/bridge.db & master.db, and pre-extracts local books.
  2. download      : Concurrently downloads all volumes of one or more unified books (or --all-pending)
                     from local ABLibrary cache or https://grpc.ablibrary.net/download/book/{sid},
                     verifies SQLite integrity, merges multi-volume pages & hierarchical TOC into
                     database/book/<xxx>/<bid>.db + staging DB for in-process JVM Lucene indexing,
                     and streams JSON progress events over stdout.
"""
import argparse
from contextlib import closing
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
import zstandard

HOME_DEFAULT = Path(__file__).resolve().parents[2]
ABL_SOURCE_DEFAULT = Path(os.environ.get("ProgramFiles", HOME_DEFAULT)) / "ABLibrary" / "backend"
DOWNLOAD_BASE_URL = "https://grpc.ablibrary.net/download"
USER_AGENT = "ABLibrary/4.56.4 (Windows NT 10.0; Win64; x64)"

CUSTOM_ID_FLOOR = 500000
BOOK_ID_BASE = 100000
AUTHOR_ID_BASE = 100000
CATEGORY_ID_BASE = 100

BRIDGE_DDL = """
CREATE TABLE IF NOT EXISTS works (
    bid INTEGER PRIMARY KEY,
    primary_sid INTEGER UNIQUE NOT NULL,
    title TEXT NOT NULL,
    authors_text TEXT NOT NULL,
    era_text TEXT NOT NULL,
    researchers_text TEXT NOT NULL,
    edition_text TEXT NOT NULL,
    publisher_text TEXT NOT NULL,
    print_year TEXT NOT NULL,
    category_text TEXT NOT NULL,
    volumes_count INTEGER NOT NULL,
    volumes_label TEXT NOT NULL,
    total_pages INTEGER NOT NULL,
    total_bytes INTEGER NOT NULL,
    installed INTEGER NOT NULL DEFAULT 0,
    source_order INTEGER NOT NULL,
    meta_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS work_volumes (
    bid INTEGER NOT NULL REFERENCES works(bid) ON DELETE CASCADE,
    vol_index INTEGER NOT NULL,
    sid INTEGER UNIQUE NOT NULL,
    part_label TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    zstd_size INTEGER NOT NULL,
    zstd_hash TEXT NOT NULL,
    abx_size INTEGER NOT NULL DEFAULT 0,
    pdf_size INTEGER NOT NULL DEFAULT 0,
    raw_json TEXT NOT NULL,
    PRIMARY KEY (bid, vol_index)
);
CREATE INDEX IF NOT EXISTS idx_work_volumes_sid ON work_volumes(sid);
CREATE INDEX IF NOT EXISTS idx_work_install_order ON works(installed, source_order);
"""

STAGING_DDL = """
CREATE TABLE pages (
    n INTEGER PRIMARY KEY,
    part TEXT NOT NULL,
    printed INTEGER NOT NULL,
    body TEXT NOT NULL,
    foot TEXT NOT NULL
);
CREATE TABLE toc (
    id INTEGER PRIMARY KEY,
    page INTEGER NOT NULL,
    parent INTEGER NOT NULL,
    title TEXT NOT NULL
);
"""

_ARABIC_DIGITS_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def book_db_path(db_root: Path, bid: int) -> Path:
    return db_root / "book" / ("%03d" % (bid % 1000)) / f"{bid}.db"


def snapshot_sqlite(src: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    # A filesystem copy can mix pages and WAL frames from different generations.
    dst = dest_dir / src.name
    with closing(sqlite3.connect(src.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)) as source, \
            closing(sqlite3.connect(str(dst), timeout=30)) as target:
        source.backup(target, pages=256)
        if target.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok":
            raise RuntimeError("فشل التحقق من لقطة SQLite")
    return dst


def parse_natural_int(val, default=999999):
    if val is None:
        return default
    s = str(val).translate(_ARABIC_DIGITS_TRANS).strip()
    m = re.search(r"\d+", s)
    return int(m.group(0)) if m else default


def display_person(a: dict) -> str:
    return (a.get("display_name") or a.get("name") or "").strip()


def death_number(a: dict) -> int:
    s = str(a.get("era") or "").translate(_ARABIC_DIGITS_TRANS).strip()
    return int(s) if s.isdecimal() and len(s) <= 4 else 99999


def volume_part_label(b: dict, fallback_idx: int) -> str:
    vl = str(b.get("volume_label") or "").strip()
    if vl:
        return vl
    vn = b.get("volume_number")
    if vn is not None and str(vn).strip():
        return str(vn).strip()
    return str(fallback_idx)


def format_volumes_summary(vols: list) -> str:
    n = len(vols)
    if n <= 1:
        lbl = str(vols[0].get("volume_label") or vols[0].get("volume_number") or "").strip()
        return f"مجلد واحد ({lbl})" if lbl and lbl != "1" else "مجلد واحد"
    first_lbl = volume_part_label(vols[0], 1)
    last_lbl = volume_part_label(vols[-1], n)
    if n == 2:
        word = "مجلدان"
    elif 3 <= n <= 10:
        word = f"{n} مجلدات"
    else:
        word = f"{n} مجلداً"
    return f"{word} ({first_lbl}–{last_lbl})"


def load_ablibrary_records(abl_src: Path):
    with tempfile.TemporaryDirectory() as tmp:
        app_db = snapshot_sqlite(abl_src / "db" / "app.db", Path(tmp))
        con = sqlite3.connect(app_db.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            con.row_factory = sqlite3.Row
            books = {}
            q_books = """
                SELECT b.id, b.v3_id, b.page_count, b.isbn, b.volume_number, b.printing_batch_no,
                       b.print_year, b.publisher_id, p.name AS publisher,
                       t.title, t.volume_label, t.printery
                FROM books b
                LEFT JOIN book_translations t ON b.id = t.book_id AND t.language_id = 'ar'
                LEFT JOIN publisher_translations p ON p.publisher_id = b.publisher_id AND p.language_id = 'ar'
                WHERE b.status = 'published' AND b.deleted_at IS NULL
                ORDER BY b.id
            """
            for idx, r in enumerate(con.execute(q_books), 1):
                bid = int(r["id"])
                books[bid] = {
                    "id": bid,
                    "order": idx,
                    "page_count": int(r["page_count"] or 0),
                    "volume_number": r["volume_number"],
                    "volume_label": r["volume_label"],
                    "printing_batch_no": r["printing_batch_no"],
                    "print_year": r["print_year"],
                    "publisher_id": r["publisher_id"],
                    "publisher": r["publisher"] or "",
                    "title": (r["title"] or f"كتاب {bid}").strip(),
                    "people": [],
                    "categories": [],
                    "attachments": {},
                }

            q_people = """
                SELECT x.book_id, x.contributor_id AS id, x.display_name, x.weight,
                       r.slug AS role, rt.name AS role_name, t.name, t.era, y.died_at
                FROM book_contributors x
                LEFT JOIN contributors y ON y.id = x.contributor_id
                LEFT JOIN contributor_translations t ON t.contributor_id = y.id AND t.language_id = (
                    SELECT language_id FROM contributor_translations WHERE contributor_id = y.id
                    ORDER BY language_id = 'ar' DESC, language_id LIMIT 1
                )
                LEFT JOIN contributions r ON r.id = x.contribution_id
                LEFT JOIN contribution_translations rt ON rt.contribution_id = r.id AND rt.language_id = 'ar'
                WHERE x.deleted_at IS NULL
                ORDER BY x.book_id, x.weight, x.id
            """
            for r in con.execute(q_people):
                b = books.get(int(r["book_id"]))
                if b is not None:
                    b["people"].append({
                        "id": int(r["id"] or 0),
                        "name": r["name"] or "",
                        "display_name": r["display_name"] or "",
                        "role": r["role"] or "",
                        "role_name": r["role_name"] or "",
                        "era": r["era"] or "",
                    })

            q_cats = """
                SELECT x.book_id, x.category_id AS id, x.weight,
                       y.weight AS category_order, y.parent_id, t.name
                FROM book_categories x
                LEFT JOIN categories y ON y.id = x.category_id
                LEFT JOIN category_translations t ON t.category_id = y.id AND t.language_id = 'ar'
                ORDER BY x.book_id, x.weight, y.weight, x.category_id
            """
            for r in con.execute(q_cats):
                b = books.get(int(r["book_id"]))
                if b is not None and r["name"]:
                    b["categories"].append({
                        "id": int(r["id"]),
                        "name": r["name"],
                        "category_order": int(r["category_order"] or 999),
                    })

            q_files = """
                SELECT a.book_id, a.context, f.id AS file_id, f.filename, f.size, f.hash
                FROM book_attachments a
                JOIN files f ON f.id = a.file_id
                WHERE f.deleted_at IS NULL
                ORDER BY a.book_id, a.weight, a.file_id
            """
            for r in con.execute(q_files):
                b = books.get(int(r["book_id"]))
                if b is not None:
                    ctx = r["context"]
                    b["attachments"][ctx] = {
                        "file_id": int(r["file_id"]),
                        "filename": r["filename"] or "",
                        "size": int(r["size"] or 0),
                        "hash": r["hash"] or "",
                    }
            return books
        finally:
            con.close()


def _vol_key(b: dict):
    vn = b.get("volume_number")
    vl = str(b.get("volume_label") or "").strip()
    if vn is not None:
        return ("n", int(vn), vl)
    if vl:
        return ("l", vl)
    return None


def _has_vol_collision(items: list) -> bool:
    if len(items) <= 1:
        return False
    seen = set()
    for b in items:
        vk = _vol_key(b)
        if vk is None:
            return True
        norm = ("n", vk[1]) if vk[0] == "n" else vk
        if norm in seen:
            return True
        seen.add(norm)
    return False


def _partition_work_group(items: list) -> list:
    if not _has_vol_collision(items):
        return [items]
    by_pub = defaultdict(list)
    for b in items:
        res = tuple(a["id"] for a in b["people"] if "research" in a["role"])
        by_pub[((b.get("publisher") or "").strip(), res)].append(b)
    out = []
    for sub in by_pub.values():
        if not _has_vol_collision(sub):
            out.append(sub)
        else:
            by_batch = defaultdict(list)
            for b in sub:
                by_batch[(b.get("printing_batch_no") or "").strip()].append(b)
            for sub2 in by_batch.values():
                if not _has_vol_collision(sub2):
                    out.append(sub2)
                else:
                    packs = []
                    for b in sorted(sub2, key=lambda x: (x.get("volume_number") if x.get("volume_number") is not None else 999999, x["id"])):
                        vk = _vol_key(b)
                        norm = (("n", vk[1]) if vk[0] == "n" else vk) if vk else None
                        placed = False
                        if norm is not None:
                            for p_list, p_set in packs:
                                if norm not in p_set:
                                    p_list.append(b)
                                    p_set.add(norm)
                                    placed = True
                                    break
                        if not placed:
                            packs.append(([b], {norm} if norm is not None else set()))
                    out.extend(p[0] for p in packs)
    return out


def group_into_unified_works(books: dict) -> list:
    prim = defaultdict(list)
    for b in books.values():
        aids = tuple(a["id"] for a in b["people"] if a["role"] == "author")
        prim[(b["title"], aids)].append(b)

    works = []
    for items in prim.values():
        for grp in _partition_work_group(items):
            grp_sorted = sorted(
                grp,
                key=lambda x: (
                    int(x["volume_number"]) if x.get("volume_number") is not None else parse_natural_int(x.get("volume_label")),
                    str(x.get("volume_label") or ""),
                    int(x["id"]),
                ),
            )
            works.append(grp_sorted)
    works.sort(key=lambda grp: grp[0]["order"])
    return works


def extract_zstd_volume(zstd_path: Path):
    """Decompress a volume .zstd SQLite file and return (pages, toc).
    pages: list of (seq_no, printed_label, body, foot)
    toc:   list of (raw_id, page_seq_no, raw_parent_id, title)
    """
    with tempfile.TemporaryDirectory() as tmp:
        pages_db = Path(tmp) / "pages.db"
        with zstd_path.open("rb") as fin, pages_db.open("wb") as fout:
            zstandard.ZstdDecompressor().copy_stream(fin, fout)
        con = sqlite3.connect(pages_db.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            chk = con.execute("PRAGMA integrity_check(1)").fetchone()
            if not chk or chk[0] != "ok":
                raise RuntimeError(f"تلف في بنية ملف الكتاب المضغوط: {zstd_path.name}")
            page_rows = con.execute(
                "SELECT id, number, label FROM pages ORDER BY number, id"
            ).fetchall()
            if not page_rows:
                raise RuntimeError(f"ملف الكتاب لا يحتوي على صفحات: {zstd_path.name}")
            seq_map = {r[0]: idx for idx, r in enumerate(page_rows, 1)}
            nodes = {}
            groups = defaultdict(list)
            for nid, pid, parent_id, raw_props in con.execute(
                "SELECT id, page_id, parent_id, properties FROM page_contents ORDER BY page_id, weight, id"
            ):
                if pid not in seq_map:
                    continue
                obj = json.loads(raw_props) if raw_props else {}
                nodes[nid] = (pid, parent_id, obj)
                groups[pid].append(nid)

            pages = []
            for pid, num, label in page_rows:
                body, foot = [], []
                for nid in groups[pid]:
                    _, parent_id, obj = nodes[nid]
                    content_txt = obj.get("Content")
                    if content_txt is None or obj.get("_type") == "footnote":
                        continue
                    is_foot = False
                    seen = set()
                    cur_p = parent_id
                    while cur_p is not None and cur_p not in seen:
                        seen.add(cur_p)
                        anc = nodes.get(cur_p)
                        if not anc:
                            break
                        if anc[2].get("_type") == "footnote":
                            is_foot = True
                        cur_p = anc[1]
                    (foot if is_foot else body).append(str(content_txt))
                lbl_str = str(label if (label is not None and str(label).strip()) else (num or seq_map[pid])).strip()
                pages.append((seq_map[pid], lbl_str, "\n".join(body), "\n".join(foot)))

            toc = []
            for tid, pid, parent_id, title in con.execute(
                "SELECT id, page_id, parent_id, title FROM page_content_references ORDER BY weight, id"
            ):
                if pid in seq_map and title and str(title).strip():
                    toc.append((int(tid), seq_map[pid], int(parent_id or 0), str(title).strip()))
            return pages, toc
        finally:
            con.close()


def extract_abx_volume(abx_path: Path):
    s = abx_path.read_text(encoding="utf-8-sig")
    if not re.search(r"<\s*/\s*الكتاب\s*>\s*$", s):
        raise RuntimeError("ملف ABX غير مكتمل")
    parts = re.split(r"<\s*صفحة\s*>\s*([^<>]*)\s*<\s*/\s*صفحة\s*>", s)

    def clean(x):
        return re.sub(
            r"<\s*/?\s*(?:لغة النص|ملحق|شعر|الكتاب|فهرس الموضوعات)\s*(?:=[^<>]*)?>", "", x
        ).strip()

    pages, toc = [], []
    note_re = r"<\s*هامش\s*>(.*?)<\s*/\s*هامش\s*>"
    toc_re = r"<\s*فهرس الموضوعات[^>]*>(.*?)<\s*/\s*فهرس الموضوعات\s*>"
    for label, chunk in zip(parts[1::2], parts[2::2]):
        n = len(pages) + 1
        foot = "\n".join(clean(y) for y in re.findall(note_re, chunk, re.S))
        body = clean(re.sub(note_re, "", chunk, flags=re.S))
        for t in re.findall(toc_re, chunk, re.S):
            ct = clean(t)
            if ct:
                toc.append((len(toc) + 1, n, 0, ct))
        pages.append((n, label.strip() or str(n), body, foot))
    if not pages:
        raise RuntimeError("ملف ABX فارغ")
    return pages, toc


def assemble_unified_book_dbs(db_root: Path, bid: int, vol_extracted: list, staging_path: Path = None):
    """Merge 1..N extracted volumes into:
      1. Shamela's native database/book/<xxx>/<bid>.db (page + title tables)
      2. Optional staging SQLite DB (pages + toc with full text for Lucene indexing)
    vol_extracted: list of (part_label, pages, toc) in volume order.
    """
    multi = len(vol_extracted) > 1
    merged_pages = []   # (global_pno, part_str, printed_int, body, foot)
    merged_toc = []     # (global_tid, global_pno, global_parent_tid, title_str)

    next_pno = 1
    next_tid = 1

    for idx, (part_lbl, pages, toc) in enumerate(vol_extracted, 1):
        part_str = str(part_lbl or idx).strip() or str(idx)
        vol_first_pno = next_pno
        local_to_global_page = {}

        for local_seq, lbl_str, body, foot in pages:
            norm_lbl = lbl_str.translate(_ARABIC_DIGITS_TRANS).strip()
            printed_int = int(norm_lbl) if norm_lbl.isdigit() else local_seq
            local_to_global_page[local_seq] = next_pno
            merged_pages.append((next_pno, part_str, printed_int, body, foot))
            next_pno += 1

        vol_root_tid = 0
        if multi:
            vol_root_tid = next_tid
            next_tid += 1
            vol_title = f"الجزء {part_str}" if not part_str.startswith(("الجزء", "المجلد", "ج")) else part_str
            merged_toc.append((vol_root_tid, vol_first_pno, 0, vol_title))

        raw_to_global_tid = {}
        # First pass assigns sequential IDs so parent references work regardless of raw ordering
        for raw_tid, local_pno, raw_parent, t_text in toc:
            raw_to_global_tid[raw_tid] = next_tid
            next_tid += 1

        for raw_tid, local_pno, raw_parent, t_text in toc:
            gtid = raw_to_global_tid[raw_tid]
            gpno = local_to_global_page.get(local_pno, vol_first_pno)
            if raw_parent and raw_parent in raw_to_global_tid and raw_to_global_tid[raw_parent] != gtid:
                gparent = raw_to_global_tid[raw_parent]
            else:
                gparent = vol_root_tid
            merged_toc.append((gtid, gpno, gparent, t_text))

    if not merged_toc and merged_pages:
        merged_toc.append((1, 1, 0, "بداية الكتاب"))

    # 1. Write Shamela native book SQLite DB atomically
    target_book_db = book_db_path(db_root, bid)
    target_book_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_book_db = target_book_db.with_name(f".{bid}.db.tmp-{uuid.uuid4().hex}")
    con = sqlite3.connect(str(tmp_book_db))
    try:
        con.execute("PRAGMA journal_mode = DELETE")
        con.execute("PRAGMA synchronous = FULL")
        con.execute("BEGIN")
        con.execute(
            "CREATE TABLE page (id INTEGER PRIMARY KEY, part TEXT, page INTEGER, number INTEGER, services TEXT)"
        )
        con.execute("CREATE INDEX part on page (part)")
        con.execute("CREATE INDEX page_id on page (page)")
        con.execute("CREATE INDEX number on page (number)")
        con.execute("CREATE TABLE title (id INTEGER PRIMARY KEY, page INTEGER, parent INTEGER)")
        con.execute("CREATE INDEX parent on title (parent)")
        con.execute("CREATE INDEX correspond on title (page)")

        con.executemany(
            "INSERT INTO page (id, part, page, number, services) VALUES (?, ?, ?, ?, NULL)",
            [(pno, part_s, pr_int, pno) for pno, part_s, pr_int, _, _ in merged_pages],
        )
        con.executemany(
            "INSERT INTO title (id, page, parent) VALUES (?, ?, ?)",
            [(tid, pno, par) for tid, pno, par, _ in merged_toc],
        )
        con.commit()
        chk = con.execute("PRAGMA integrity_check(1)").fetchone()
        if not chk or chk[0] != "ok":
            raise RuntimeError("فشل فحص سلامة قاعدة صفحات الكتاب")
    finally:
        con.close()

    replaced = False
    for _ in range(5):
        try:
            os.replace(str(tmp_book_db), str(target_book_db))
            replaced = True
            break
        except OSError:
            time.sleep(0.2)
    if not replaced:
        scon = sqlite3.connect(str(tmp_book_db))
        dcon = sqlite3.connect(str(target_book_db), timeout=15.0)
        try:
            scon.backup(dcon)
        finally:
            dcon.close()
            scon.close()
        try:
            tmp_book_db.unlink()
        except OSError:
            pass

    # 2. Write staging DB for fast Lucene indexing
    if staging_path is not None:
        staging_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_st = staging_path.with_name(f".{staging_path.name}.tmp-{uuid.uuid4().hex}")
        scon = sqlite3.connect(str(tmp_st))
        try:
            scon.execute("PRAGMA journal_mode = DELETE")
            scon.execute("PRAGMA synchronous = FULL")
            scon.executescript("BEGIN;" + STAGING_DDL)
            scon.executemany(
                "INSERT INTO pages VALUES (?, ?, ?, ?, ?)",
                merged_pages,
            )
            scon.executemany(
                "INSERT INTO toc VALUES (?, ?, ?, ?)",
                merged_toc,
            )
            scon.commit()
        finally:
            scon.close()
        os.replace(str(tmp_st), str(staging_path))

    return len(merged_pages), len(merged_toc)


def fetch_and_extract_single_volume(sid: int, part_label: str, cache_dir: Path, abl_src: Path, stop_event: threading.Event):
    """Resolve volume from local ABLibrary / cache or download from grpc.ablibrary.net, then extract (pages, toc)."""
    if stop_event.is_set():
        raise InterruptedError("تم إيقاف التنزيل")

    # 1. Check existing local ABLibrary backend/book/{sid}.zstd or local cache
    candidates = [
        cache_dir / "book" / f"{sid}.zstd",
        abl_src / "book" / f"{sid}.zstd",
    ]
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            try:
                pages, toc = extract_zstd_volume(cand)
                return part_label, pages, toc
            except Exception:
                if cand.parent == cache_dir / "book":
                    try:
                        cand.unlink()
                    except OSError:
                        pass

    abx_local = abl_src / "abx" / f"{sid}.abx"
    if abx_local.is_file() and abx_local.stat().st_size > 0:
        try:
            pages, toc = extract_abx_volume(abx_local)
            return part_label, pages, toc
        except Exception:
            pass

    # 2. Download .zstd from official ABLibrary server
    (cache_dir / "book").mkdir(parents=True, exist_ok=True)
    cached_zstd = cache_dir / "book" / f"{sid}.zstd"
    url_zstd = f"{DOWNLOAD_BASE_URL}/book/{sid}"

    last_err = None
    for attempt in range(1, 5):
        if stop_event.is_set():
            raise InterruptedError("تم إيقاف التنزيل")
        tmp_part = cache_dir / "book" / f".{sid}.zstd.part-{uuid.uuid4().hex}"
        try:
            req = urllib.request.Request(url_zstd, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=45) as resp, tmp_part.open("wb") as fout:
                while True:
                    if stop_event.is_set():
                        raise InterruptedError("تم إيقاف التنزيل")
                    chunk = resp.read(131072)
                    if not chunk:
                        break
                    fout.write(chunk)
                fout.flush()
            pages, toc = extract_zstd_volume(tmp_part)
            os.replace(str(tmp_part), str(cached_zstd))
            return part_label, pages, toc
        except InterruptedError:
            raise
        except Exception as e:
            last_err = e
            if attempt < 4:
                time.sleep(min(4.0, 0.7 * (2 ** (attempt - 1))))
        finally:
            if tmp_part.exists():
                try:
                    tmp_part.unlink()
                except OSError:
                    pass

    # 3. Fallback to /download/abx/{sid}
    url_abx = f"{DOWNLOAD_BASE_URL}/abx/{sid}"
    tmp_abx = cache_dir / "book" / f".{sid}.abx.part-{uuid.uuid4().hex}"
    try:
        req = urllib.request.Request(url_abx, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw_abx = resp.read()
        tmp_abx.write_bytes(raw_abx)
        pages, toc = extract_abx_volume(tmp_abx)
        return part_label, pages, toc
    except Exception:
        raise RuntimeError(f"تعذر تنزيل المجلد ({sid}): {last_err}")
    finally:
        if tmp_abx.exists():
            try:
                tmp_abx.unlink()
            except OSError:
                pass


def cmd_build_catalog(home: Path, abl_src: Path):
    db_root = home / "database"
    master_db = db_root / "master.db"
    cover_db = db_root / "cover.db"
    abl_dir = db_root / "abl"
    bridge_db = abl_dir / "bridge.db"
    staging_dir = abl_dir / "staging"

    print("1) Reading ABLibrary catalog from", abl_src)
    books = load_ablibrary_records(abl_src)
    works = group_into_unified_works(books)
    print(f"   Loaded {len(books)} published volumes -> unified into {len(works)} works.")

    # Prepare authors & categories mappings (< 500,000)
    authors_rows = {}
    categories_rows = {}
    unspecified_aid = AUTHOR_ID_BASE
    authors_rows[unspecified_aid] = (unspecified_aid, "مؤلف غير محدد", 99999, "", 1)
    unspecified_cid = CATEGORY_ID_BASE
    categories_rows[unspecified_cid] = (unspecified_cid, "كتب عامة", 9999)

    for grp in works:
        b0 = grp[0]
        aa = [a for a in b0["people"] if a["role"] == "author"]
        for a in aa:
            aid = AUTHOR_ID_BASE + int(a["id"])
            if aid not in authors_rows:
                dnum = death_number(a)
                authors_rows[aid] = (aid, a["name"] or display_person(a) or "مؤلف غير محدد", dnum, a.get("era") or "", 1)
        for cat in b0["categories"]:
            cid = CATEGORY_ID_BASE + int(cat["id"])
            if cid not in categories_rows:
                categories_rows[cid] = (cid, cat["name"], int(cat["category_order"] or 999))

    print("2) Purging old Shamela (<500,000) books from master.db & cover.db while preserving personal books...")
    mcon = sqlite3.connect(str(master_db), timeout=30.0)
    try:
        mcon.execute("PRAGMA foreign_keys = OFF")
        mcon.execute("PRAGMA journal_mode = DELETE")
        mcon.execute("ATTACH DATABASE ? AS covers", (str(cover_db),))
        mcon.execute("BEGIN IMMEDIATE")

        personal_cats = {
            int(r[0]) for r in mcon.execute(
                "SELECT DISTINCT book_category FROM book WHERE book_id >= ?", (CUSTOM_ID_FLOOR,)
            ) if r[0] is not None
        }
        personal_cats.add(39)

        mcon.execute("DELETE FROM author_book WHERE book_id < ?", (CUSTOM_ID_FLOOR,))
        mcon.execute("DELETE FROM coauthor_book WHERE book_id < ?", (CUSTOM_ID_FLOOR,))
        mcon.execute("DELETE FROM book WHERE book_id < ?", (CUSTOM_ID_FLOOR,))
        mcon.execute("DELETE FROM covers.cover WHERE id < ?", (CUSTOM_ID_FLOOR,))
        mcon.execute("DELETE FROM author WHERE author_id < ?", (CUSTOM_ID_FLOOR,))
        placeholders = ",".join("?" for _ in personal_cats)
        mcon.execute(
            f"DELETE FROM category WHERE category_id NOT IN ({placeholders})",
            tuple(personal_cats),
        )
        mcon.commit()
        mcon.execute("DETACH DATABASE covers")
    finally:
        mcon.close()

    # Remove old <500,000 book SQLite files from database/book
    removed_files = 0
    for p in (db_root / "book").rglob("*.db*"):
        stem = p.name.split(".")[0]
        if stem.isdecimal() and int(stem) < CUSTOM_ID_FLOOR:
            p.unlink()
            removed_files += 1
    print(f"   Removed {removed_files} old Shamela book files.")

    # Reset bridge.db & staging
    if abl_dir.exists():
        shutil.rmtree(abl_dir)
    abl_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    bcon = sqlite3.connect(str(bridge_db), timeout=30)
    mcon = sqlite3.connect(str(master_db), timeout=30.0)
    preinstalled_count = 0
    try:
        bcon.execute("PRAGMA journal_mode = WAL")
        bcon.execute("PRAGMA synchronous = NORMAL")
        bcon.execute("PRAGMA foreign_keys = ON")
        bcon.executescript("BEGIN;" + BRIDGE_DDL)

        mcon.execute("PRAGMA journal_mode = DELETE")
        mcon.execute("PRAGMA synchronous = FULL")
        mcon.execute("BEGIN IMMEDIATE")

        mcon.executemany(
            "INSERT OR REPLACE INTO author (author_id, author_name, death_number, death_text, alpha) VALUES (?, ?, ?, ?, ?)",
            list(authors_rows.values()),
        )
        mcon.executemany(
            "INSERT OR REPLACE INTO category (category_id, category_name, category_order) VALUES (?, ?, ?)",
            list(categories_rows.values()),
        )

        book_cols = (
            "book_id,book_name,book_category,book_type,book_date,authors,main_author,printed,"
            "group_id,hidden,major_online,minor_online,major_ondisk,minor_ondisk,"
            "pdf_links,pdf_ondisk,pdf_online,cover_ondisk,cover_online,meta_data,"
            "parent,alpha,group_order,book_up"
        )
        q_insert_book = f"INSERT INTO book ({book_cols}) VALUES ({','.join('?' * 24)})"

        for work_order, grp in enumerate(works, 1):
            b0 = grp[0]
            primary_sid = int(b0["id"])
            bid = BOOK_ID_BASE + primary_sid
            title = b0["title"]

            aa = [a for a in b0["people"] if a["role"] == "author"]
            aids = [AUTHOR_ID_BASE + int(a["id"]) for a in aa] if aa else [unspecified_aid]
            authors_txt = "، ".join(display_person(a) for a in aa) if aa else "مؤلف غير محدد"
            era_txt = "، ".join((a.get("era") or "—") for a in aa) if aa else ""
            researchers_txt = "، ".join(
                dict.fromkeys(display_person(a) for v in grp for a in v["people"] if "research" in a["role"] and display_person(a))
            )
            editions = list(dict.fromkeys(str(v["printing_batch_no"]).strip() for v in grp if v.get("printing_batch_no") and str(v["printing_batch_no"]).strip()))
            edition_txt = " / ".join(editions[:2]) if editions else ""
            publishers = list(dict.fromkeys(v["publisher"].strip() for v in grp if v.get("publisher") and v["publisher"].strip()))
            publisher_txt = " / ".join(publishers[:2]) if publishers else ""
            years = list(dict.fromkeys(str(v["print_year"]).strip() for v in grp if v.get("print_year") and str(v["print_year"]).strip()))
            year_txt = " / ".join(years[:2]) if years else ""
            cat_txt = "، ".join(c["name"] for c in b0["categories"]) if b0["categories"] else "كتب عامة"
            cat_id = (CATEGORY_ID_BASE + int(b0["categories"][0]["id"])) if b0["categories"] else unspecified_cid

            vols_count = len(grp)
            vols_lbl = format_volumes_summary(grp)
            total_pages = sum(int(v.get("page_count") or 0) for v in grp)
            total_bytes = sum(int(v["attachments"].get("book_db", {}).get("size") or 0) for v in grp)
            dnum = death_number(aa[0]) if aa else 99999

            # Check if ALL volumes of this work already exist locally in ABLibrary backend/book
            all_local = all((abl_src / "book" / f"{v['id']}.zstd").is_file() for v in grp)
            is_installed = 0
            if all_local:
                try:
                    extracted = []
                    for v_idx, v in enumerate(grp, 1):
                        plbl = volume_part_label(v, v_idx)
                        pages, toc = extract_zstd_volume(abl_src / "book" / f"{v['id']}.zstd")
                        extracted.append((plbl, pages, toc))
                    actual_pages, _ = assemble_unified_book_dbs(
                        db_root, bid, extracted, staging_path=staging_dir / f"{bid}.db"
                    )
                    total_pages = actual_pages
                    is_installed = 1
                    preinstalled_count += 1
                except Exception:
                    traceback.print_exc()
                    is_installed = 0

            meta_dict = {
                "abl2s": primary_sid,
                "volumes_count": vols_count,
                "volumes": vols_lbl,
                "edition": edition_txt,
                "publisher": publisher_txt,
                "research": researchers_txt,
                "source_order": work_order,
            }
            meta_str = json.dumps(meta_dict, ensure_ascii=False, separators=(",", ":"))

            bcon.execute(
                "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    bid,
                    primary_sid,
                    title,
                    authors_txt,
                    era_txt,
                    researchers_txt,
                    edition_txt,
                    publisher_txt,
                    year_txt,
                    cat_txt,
                    vols_count,
                    vols_lbl,
                    total_pages,
                    total_bytes,
                    is_installed,
                    work_order,
                    meta_str,
                ),
            )

            for v_idx, v in enumerate(grp, 1):
                z_att = v["attachments"].get("book_db", {})
                a_att = v["attachments"].get("abx", {})
                p_att = v["attachments"].get("pdf", {})
                bcon.execute(
                    "INSERT INTO work_volumes VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        bid,
                        v_idx,
                        int(v["id"]),
                        volume_part_label(v, v_idx),
                        int(v.get("page_count") or 0),
                        int(z_att.get("size") or 0),
                        str(z_att.get("hash") or ""),
                        int(a_att.get("size") or 0),
                        int(p_att.get("size") or 0),
                        json.dumps(v, ensure_ascii=False, separators=(",", ":")),
                    ),
                )

            mcon.execute(
                q_insert_book,
                (
                    bid,
                    title,
                    cat_id,
                    1,
                    dnum,
                    ", ".join(map(str, aids)),
                    aids[0],
                    1,
                    bid,
                    0,
                    1,              # major_online = 1 (available for download!)
                    0,
                    is_installed,   # major_ondisk = 1 if installed, 0 if not yet downloaded
                    0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    meta_str,
                    None,
                    1,
                    work_order,
                    0,
                ),
            )
            mcon.executemany(
                "INSERT OR IGNORE INTO author_book (author_id, book_id) VALUES (?, ?)",
                [(aid, bid) for aid in aids],
            )

        bcon.commit()
        mcon.commit()

        # Vacuum & verify master.db and cover.db
        for db_p in (master_db, cover_db, bridge_db):
            vc = sqlite3.connect(str(db_p))
            try:
                vc.execute("VACUUM")
                chk = vc.execute("PRAGMA integrity_check(1)").fetchone()
                if not chk or chk[0] != "ok":
                    raise RuntimeError(f"Integrity failed for {db_p}")
            finally:
                vc.close()

        # Update book_versions.jsonl and catalogue.json
        vcon = sqlite3.connect(str(master_db))
        try:
            ver_rows = vcon.execute(
                "SELECT book_id, major_ondisk, minor_ondisk FROM book WHERE major_ondisk > 0 ORDER BY book_id"
            ).fetchall()
            cat_books = vcon.execute(
                "SELECT book_id, book_name FROM book WHERE book_id < ? ORDER BY book_id",
                (CUSTOM_ID_FLOOR,),
            ).fetchall()
            cat_authors = vcon.execute(
                "SELECT author_id, author_name FROM author WHERE author_id < ? ORDER BY author_id",
                (CUSTOM_ID_FLOOR,),
            ).fetchall()
        finally:
            vcon.close()

        ver_lines = "".join(json.dumps(list(r), separators=(",", ":")) + "\n" for r in ver_rows)
        atomic_write(db_root / "book_versions.jsonl", ver_lines.encode("utf-8"))

        cat_path = db_root / "catalogue.json"
        vcon2 = sqlite3.connect(str(master_db))
        try:
            mrow_ver = vcon2.execute("SELECT value FROM version WHERE key = 'master'").fetchone()
            master_ver = int(mrow_ver[0]) if mrow_ver and mrow_ver[0] is not None else 1
        finally:
            vcon2.close()
        header_obj = {
            "version": master_ver,
            "M": "",
            "books_count": len(cat_books),
            "books_sum": sum(r[0] for r in cat_books),
            "authors_count": len(cat_authors),
            "authors_sum": sum(r[0] for r in cat_authors),
        }
        cat_text = (
            json.dumps(header_obj, ensure_ascii=False, separators=(",", ":"))[:-1]
            + ',\n"books": '
            + json.dumps([list(r) for r in cat_books], ensure_ascii=False, separators=(",", ":"))
            + ',\n"authors": '
            + json.dumps([list(r) for r in cat_authors], ensure_ascii=False, separators=(",", ":"))
            + "}\n"
        )
        atomic_write(cat_path, cat_text.encode("utf-8"))

        # Clear Lucene metadata/text store indexes (keeping aya & esnad untouched!)
        for idx_name in ("author", "s_author", "book", "s_book", "page", "title"):
            p = db_root / "store" / idx_name
            if p.exists():
                shutil.rmtree(p)
            p.mkdir(parents=True, exist_ok=True)

        atomic_write(
            abl_dir / "index.json",
            (json.dumps({"authors": 0, "books": 0, "complete": False}, indent=2) + "\n").encode("utf-8"),
        )
        print(f"3) Catalog build complete! Unified works={len(works)}, Pre-installed={preinstalled_count}, On-disk total={len(ver_rows)}.")
    finally:
        bcon.close()
        mcon.close()


def cmd_download(home: Path, abl_src: Path, bids: list, all_pending: bool, workers: int):
    db_root = home / "database"
    abl_dir = db_root / "abl"
    bridge_db = abl_dir / "bridge.db"
    cache_dir = abl_dir / "cache"
    staging_dir = abl_dir / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(bridge_db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if all_pending:
            target_works = con.execute(
                "SELECT bid, title, volumes_count FROM works WHERE installed = 0 ORDER BY bid"
            ).fetchall()
        else:
            if not bids:
                emit({"event": "done", "installed": 0, "skipped": 0, "failed": []})
                return
            ph = ",".join("?" for _ in bids)
            target_works = con.execute(
                f"SELECT bid, title, volumes_count FROM works WHERE bid IN ({ph}) ORDER BY bid",
                tuple(bids),
            ).fetchall()

        work_vols_map = {}
        for bid, _, _ in target_works:
            work_vols_map[bid] = con.execute(
                "SELECT vol_index, sid, part_label FROM work_volumes WHERE bid = ? ORDER BY vol_index",
                (bid,),
            ).fetchall()
    finally:
        con.close()

    total_works = len(target_works)
    emit({"event": "start", "total_works": total_works})

    stop_event = threading.Event()
    installed_cnt = 0
    failed_list = []

    for w_idx, (bid, title, vols_count) in enumerate(target_works, 1):
        vols = work_vols_map.get(bid, [])
        if not vols:
            failed_list.append([bid, title, "لا توجد بيانات مجلدات"])
            emit({"event": "book_error", "bid": bid, "title": title, "error": "لا توجد بيانات مجلدات"})
            continue

        emit({
            "event": "book_start",
            "bid": bid,
            "title": title,
            "work_index": w_idx,
            "total_works": total_works,
            "volumes_count": len(vols),
        })

        try:
            results_by_idx = {}
            max_w = min(max(1, workers), len(vols), 6)
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                fut_map = {
                    pool.submit(
                        fetch_and_extract_single_volume,
                        int(sid),
                        str(part_lbl),
                        cache_dir,
                        abl_src,
                        stop_event,
                    ): (int(v_idx), int(sid), str(part_lbl))
                    for v_idx, sid, part_lbl in vols
                }
                done_vols = 0
                for fut in as_completed(fut_map):
                    v_idx, sid, part_lbl = fut_map[fut]
                    res = fut.result()
                    results_by_idx[v_idx] = res
                    done_vols += 1
                    emit({
                        "event": "volume_progress",
                        "bid": bid,
                        "title": title,
                        "work_index": w_idx,
                        "total_works": total_works,
                        "done_volumes": done_vols,
                        "volumes_count": len(vols),
                    })

            ordered_extracted = [results_by_idx[v_idx] for v_idx, _, _ in vols]
            staging_db = staging_dir / f"{bid}.db"
            pages_cnt, toc_cnt = assemble_unified_book_dbs(
                db_root, bid, ordered_extracted, staging_path=staging_db
            )
            installed_cnt += 1
            emit({
                "event": "book_ready",
                "bid": bid,
                "title": title,
                "work_index": w_idx,
                "total_works": total_works,
                "pages_count": pages_cnt,
                "toc_count": toc_cnt,
                "staging_db": str(staging_db),
                "sids": [int(sid) for _, sid, _ in vols],
            })
        except Exception as e:
            err_msg = str(e)
            failed_list.append([bid, title, err_msg])
            emit({
                "event": "book_error",
                "bid": bid,
                "title": title,
                "work_index": w_idx,
                "total_works": total_works,
                "error": err_msg,
            })

    emit({
        "event": "done",
        "installed": installed_cnt,
        "total_works": total_works,
        "failed": failed_list,
    })


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-catalog")
    p_build.add_argument("--home", default=str(HOME_DEFAULT))
    p_build.add_argument("--abl-source", default=str(ABL_SOURCE_DEFAULT))

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--home", default=str(HOME_DEFAULT))
    p_dl.add_argument("--abl-source", default=str(ABL_SOURCE_DEFAULT))
    p_dl.add_argument("--bids", default="")
    p_dl.add_argument("--all-pending", action="store_true")
    p_dl.add_argument("--workers", type=int, default=6)

    args = ap.parse_args()
    if args.cmd == "build-catalog":
        cmd_build_catalog(Path(args.home), Path(args.abl_source))
    elif args.cmd == "download":
        bids = [int(x) for x in args.bids.split(",") if x.strip().isdigit()]
        cmd_download(Path(args.home), Path(args.abl_source), bids, args.all_pending, args.workers)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
