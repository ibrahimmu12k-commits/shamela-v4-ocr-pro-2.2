# -*- coding: utf-8 -*-
"""Adds an «المضافة» (Added Books) tab at the bottom of Shamela's SelectWidget sidebar.

Displays every custom/uploaded book stored in the library (tracked in
database/user/custom_books_ext.db -> layer1_sources and/or master.db with
book_id >= CUSTOM_ID_FLOOR or meta_data containing custom_ext), using
Shamela's native BooksWidget/ShowBase view so search, filtering, betaka,
opening, export, and deletion all work natively.
"""
from __future__ import print_function

import os
import sqlite3
import threading
import time
from contextlib import closing
import traceback
from pathlib import Path

from qtpy.QtCore import Qt, Signal, Slot
from qtpy.QtWidgets import QMenu, QMessageBox, QSizePolicy

from shamela_ext import shamela_sync
from shamela_ext.catalog_guard import CUSTOM_ID_FLOOR

_installed = False


_cache_lock = threading.Lock()
_cache = (None, 0, ())


def _stamp(path):
    try:
        st = os.stat(str(path))
        return st.st_mtime_ns, st.st_size, st.st_ino
    except FileNotFoundError:
        return None


def _read_ids(home):
    """Use independent short-lived readers. Never share a Qt thread's CoreDb cursor."""
    global _cache
    paths = [Path(shamela_sync.get_ext_db_path(home)), Path(home) / "database" / "master.db"]
    stamp = tuple((str(p), _stamp(p), _stamp(str(p) + "-wal")) for p in paths)
    with _cache_lock:
        if stamp == _cache[0] and time.monotonic() < _cache[1]:
            return _cache[2]
    ids = {}
    incomplete = set()
    for index, path in enumerate(paths):
        if not path.is_file():
            continue
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as con:
            if index == 0:
                incomplete = {bid for (bid,) in con.execute(
                    "SELECT shamela_book_id FROM layer1_sources "
                    "WHERE shamela_book_id IS NOT NULL AND sync_state!='indexed'")}
                rows = con.execute("SELECT shamela_book_id FROM layer1_sources "
                                   "WHERE shamela_book_id IS NOT NULL AND sync_state='indexed' "
                                   "ORDER BY created_at DESC, shamela_book_id DESC")
            else:
                rows = con.execute("SELECT book_id FROM book WHERE major_ondisk>0 AND "
                                   "(book_id>=? OR meta_data LIKE ?) ORDER BY book_id DESC",
                                   (CUSTOM_ID_FLOOR, '%"custom_ext"%'))
            for (bid,) in rows:
                if bid not in incomplete:
                    ids[int(bid)] = None
    result = tuple(ids)
    with _cache_lock:
        _cache = (stamp, time.monotonic() + 2, result)
    return result


def get_added_book_ids(allowed_set=None):
    return [bid for bid in _read_ids(shamela_sync.get_shamela_home())
            if allowed_set is None or bid in allowed_set]


def _make_show_added_books_class():
    import bookslist

    class ShowAddedBooks(bookslist.ShowBase):
        _loaded = Signal(object, str)

        def __init__(self, select_widget):
            self._loading = False
            self._reload_pending = False
            self._keep_position = False
            self._ready = False
            super(ShowAddedBooks, self).__init__(select_widget, "added_books")
            self._loaded.connect(self._apply_ids, Qt.QueuedConnection)
            self._ready = True
            self.setSay("قائمة الكتب المضافة")
            self.setSource()
            view = getattr(self.books, "view", None)
            if view is not None:
                view.setContextMenuPolicy(Qt.CustomContextMenu)
                view.customContextMenuRequested.connect(self._on_context_menu)

        def setSource(self, keep_position=False):
            if not self._ready:
                return
            self._keep_position = keep_position
            if self._loading:
                self._reload_pending = True
                return
            self._loading = True
            home = shamela_sync.get_shamela_home()
            signal = self._loaded

            def load():
                try:
                    ids, error = _read_ids(home), ""
                except Exception as exc:
                    ids, error = (), str(exc)
                try:
                    signal.emit(ids, error)
                except RuntimeError:
                    return  # The tab was destroyed during the database read.

            threading.Thread(target=load, name="shamela-added-books", daemon=True).start()

        @Slot(object, str)
        def _apply_ids(self, ids, error):
            self._loading = False
            if self._reload_pending:
                self._reload_pending = False
                self.setSource(self._keep_position)
                return
            if error:
                self.setSay("تعذّر تحميل الكتب المضافة — " + error)
                return
            self.setSay("قائمة الكتب المضافة")
            allowed = getattr(self.select_widget, "allowed_set", None)
            visible = [bid for bid in ids if allowed is None or bid in allowed]
            self.books.setSource(visible, keep_position=self._keep_position)

        def reinstall(self):
            self.setSource(keep_position=True)

        def _get_book_titles(self, book_ids):
            import dbmanager
            cursor = dbmanager.CoreDb().cur
            names = {}
            for start in range(0, len(book_ids), 400):
                ids = [int(b) for b in book_ids[start:start + 400]]
                query = "SELECT book_id,book_name FROM book WHERE book_id IN ({})"
                names.update(cursor.execute(query.format(",".join("?" for _ in ids)), ids).fetchall())
            return [names.get(int(b)) or str(b) for b in book_ids]

        def _on_context_menu(self, pos):
            view = getattr(self.books, "view", None)
            if view is None:
                return
            idx = view.indexAt(pos)
            if idx.isValid():
                sel_model = view.selectionModel()
                if sel_model is not None and not sel_model.isRowSelected(idx.row(), idx.parent()):
                    view.selectRow(idx.row())

            selected_ids = list(self.books.selectedIds() or [])
            if not selected_ids:
                return

            menu = QMenu(view)
            menu.setLayoutDirection(Qt.RightToLeft)
            if len(selected_ids) == 1:
                label = "حذف الكتاب المضاف"
            else:
                label = "حذف الكتب المضافة المحددة ({})".format(len(selected_ids))
            act_delete = menu.addAction(label)
            chosen = menu.exec_(view.viewport().mapToGlobal(pos))
            if chosen == act_delete:
                self._confirm_and_delete(selected_ids)

        def _confirm_and_delete(self, book_ids):
            titles = self._get_book_titles(book_ids)
            if len(titles) == 1:
                msg = (
                    "هل أنت متأكد من حذف الكتاب المضاف نهائياً من المكتبة؟\n\n"
                    "«{}»\n\n"
                    "سيتم حذف الكتاب وملفاته وفهرسته من البحث بشكل كامل."
                ).format(titles[0])
            else:
                preview = "\n".join("• " + t for t in titles[:10])
                if len(titles) > 10:
                    preview += "\n• ... ({} كتاباً إضافياً)".format(len(titles) - 10)
                msg = (
                    "هل أنت متأكد من حذف الكتب المضافة المحددة نهائياً ({}) من المكتبة؟\n\n"
                    "{}\n\n"
                    "سيتم حذف الكتب وملفاتها وفهرستها من البحث بشكل كامل."
                ).format(len(titles), preview)

            box = QMessageBox(self)
            box.setLayoutDirection(Qt.RightToLeft)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("تأكيد حذف الكتب المضافة")
            box.setText(msg)
            btn_yes = box.addButton("حذف نهائي", QMessageBox.DestructiveRole)
            btn_no = box.addButton("إلغاء", QMessageBox.RejectRole)
            box.setDefaultButton(btn_no)
            box.exec_()
            if box.clickedButton() != btn_yes:
                return

            errors = []
            for bid in book_ids:
                try:
                    shamela_sync.delete_custom_book(bid)
                except Exception as exc:
                    traceback.print_exc()
                    errors.append("{}: {}".format(bid, exc))

            self.setSource(keep_position=False)
            try:
                if hasattr(self.select_widget, "reinstall"):
                    self.select_widget.reinstall()
            except Exception:
                pass

            if errors:
                err_box = QMessageBox(self)
                err_box.setLayoutDirection(Qt.RightToLeft)
                err_box.setIcon(QMessageBox.Critical)
                err_box.setWindowTitle("تعذّر حذف بعض الكتب")
                err_box.setText("حدث خطأ أثناء حذف:\n" + "\n".join(errors))
                err_box.exec_()

    return ShowAddedBooks


def _attach_added_books_tab(select_widget):
    if getattr(select_widget, "_added_books_btn", None) is not None:
        return

    import customs
    from selectwidget import FittingToolBar

    toolbar = None
    for tb in select_widget.findChildren(FittingToolBar):
        toolbar = tb
        break
    if toolbar is None:
        return

    group = getattr(select_widget, "group", None)
    if group is None:
        return

    btn = customs.customToolButton(
        ":/icons/open_book.png",
        "الكتب التي تمت إضافتها ورفعها إلى المكتبة",
        slot=select_widget.showAddedBooks,
        iconsize=toolbar.iconSize().width() or 24,
        text="المضافة",
        text_below=True,
    )
    btn.setObjectName("shamelaExtAddedBooksTabButton")
    btn.setCheckable(True)
    btn.setAutoRaise(True)
    btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    group.addButton(btn)
    toolbar.addButton(btn)
    if hasattr(toolbar, "measureModes"):
        try:
            toolbar.measureModes()
        except Exception:
            pass

    select_widget._added_books_btn = btn
    select_widget.added_books = None


def install_added_books_tab():
    global _installed
    if _installed:
        return
    try:
        import selectwidget as sw_mod
        SelectWidget = sw_mod.SelectWidget
        if getattr(SelectWidget, "_shamela_ext_added_tab_patched", False):
            _installed = True
            return

        ShowAddedBooks = _make_show_added_books_class()
        orig_init = SelectWidget.__init__

        def show_added_books(self):
            if getattr(self, "added_books", None) is None:
                self.added_books = ShowAddedBooks(self)
                self.pages.addWidget(self.added_books)
            else:
                self.added_books.setSource(keep_position=False)
            self.pages.setCurrentWidget(self.added_books)
            btn = getattr(self, "_added_books_btn", None)
            if btn is not None and not btn.isChecked():
                btn.setChecked(True)
            try:
                self.testSelection()
            except Exception:
                pass
            if hasattr(self, "check_uncheck_groups"):
                self.check_uncheck_groups.setVisible(False)
            if hasattr(self, "showSelectors"):
                is_control = (getattr(self, "context", None) == "control_t")
                self.showSelectors(not is_control)
                if not is_control and hasattr(self, "check_uncheck_groups"):
                    self.check_uncheck_groups.setVisible(False)
            try:
                self.added_books.books.filter_text.setFocus()
            except Exception:
                pass

        def patched_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            try:
                _attach_added_books_tab(self)
            except Exception:
                traceback.print_exc()

        SelectWidget.showAddedBooks = show_added_books
        SelectWidget.__init__ = patched_init
        SelectWidget._shamela_ext_added_tab_patched = True
        _installed = True
    except Exception:
        traceback.print_exc()
