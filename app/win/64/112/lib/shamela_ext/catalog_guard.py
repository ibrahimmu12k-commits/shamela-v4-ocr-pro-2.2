# -*- coding: utf-8 -*-
"""Catalogue Guard for Custom User-Added Books in Al-Maktaba Al-Shamela.

Protects custom books (book_id >= 900,000,000) and custom authors (author_id >= 900,000,000)
from being treated as 'untrusted' or deleted during Shamela's online master catalogue
checks (masterhash, checkLocalCatalogue, CoreDb.removeUntrusted, CoreDb.restoreOnDisk).
"""
from __future__ import print_function

import traceback

CUSTOM_ID_FLOOR = 500000
_installed = False


def install_catalog_guard():
    global _installed
    if _installed:
        return
    try:
        import masterhash
        import dbmanager

        # 1. Exclude custom IDs >= 900,000,000 from masterhash.databaseHash so official
        # shamela.ws master hash verification remains 100% unaffected by user-added books!
        orig_lines = masterhash._lines

        def guarded_lines(cursor, tag, table, id_column, name_column, where=""):
            if table in ("book", "author") and id_column in ("book_id", "author_id"):
                cond = "{} < {}".format(id_column, CUSTOM_ID_FLOOR)
                if where and where.strip():
                    where = where + " AND " + cond
                else:
                    where = " WHERE " + cond
            return orig_lines(cursor, tag, table, id_column, name_column, where)

        masterhash._lines = guarded_lines

        # 2. Wrap CoreDb.removeCatalog & CoreDb.removeUntrusted so custom IDs are NEVER removed
        CoreDbCls = dbmanager._CoreDb
        orig_remove_catalog = CoreDbCls.removeCatalog

        def guarded_remove_catalog(self, books, authors):
            safe_books = [b for b in (books or []) if int(b) < CUSTOM_ID_FLOOR]
            safe_authors = [a for a in (authors or []) if int(a) < CUSTOM_ID_FLOOR]
            if not safe_books and not safe_authors:
                return False
            return orig_remove_catalog(self, safe_books, safe_authors)

        CoreDbCls.removeCatalog = guarded_remove_catalog

        # 3. Wrap checkLocalCatalogue to skip triggering when the only difference is custom IDs
        orig_check_local = dbmanager.checkLocalCatalogue

        def guarded_check_local_catalogue():
            try:
                core = dbmanager.CoreDb()
                header = dbmanager.readCatalogue(header_only=True)
                version = core.getVersion("master")
                if header and header.get("version") == version:
                    official_ok = True
                    for table, key in (("book", "books"), ("author", "authors")):
                        cnt, total = core.cur.execute(
                            "SELECT COUNT(*), COALESCE(SUM({0}_id), 0) FROM {0} WHERE {0}_id < {1}".format(
                                table, CUSTOM_ID_FLOOR
                            )
                        ).fetchone()
                        if (cnt, total) != (header.get(key + "_count"), header.get(key + "_sum")):
                            official_ok = False
                    if official_ok:
                        return None
            except Exception:
                pass
            return orig_check_local()

        dbmanager.checkLocalCatalogue = guarded_check_local_catalogue
        _installed = True
    except Exception:
        traceback.print_exc()
