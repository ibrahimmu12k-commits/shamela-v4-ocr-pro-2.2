# -*- coding: utf-8 -*-
"""Unified Multi-Volume Ahlulbayt Library Download & Install Dialog (Python 3.7 + PySide2).

Bound to Shamela's top-left Checkmark (✓) toolbar button (UpdateToolbar / Ctrl+U).
"""
from __future__ import print_function

import json
import os
import sqlite3
import subprocess
import traceback

from qtpy import QtCore as C
from qtpy import QtGui as G
from qtpy import QtWidgets as W

from shamela_ext import shamela_sync
from shamela_ext.abl_bridge import indexer


def _format_size(num_bytes):
    b = int(num_bytes or 0)
    if b <= 0:
        return "—"
    if b < 1024 * 1024:
        return "{:.0f} ك.ب".format(max(1.0, b / 1024.0))
    return "{:.1f} م.ب".format(b / (1024.0 * 1024.0))


class UnifiedWorksModel(C.QAbstractTableModel):
    HEADERS = [
        "العنوان",
        "المؤلف",
        "المجلدات / الأجزاء",
        "التصنيف",
        "المحقق / الطبعة",
        "الصفحات",
        "الحجم",
        "الحالة",
    ]
    ROLE_BID = C.Qt.UserRole + 1
    ROLE_INSTALLED = C.Qt.UserRole + 2
    ROLE_VOLS_COUNT = C.Qt.UserRole + 3
    ROLE_SEARCH_TEXT = C.Qt.UserRole + 4

    def __init__(self, parent=None):
        super(UnifiedWorksModel, self).__init__(parent)
        self.rows = []
        self._bid_to_row = {}

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = rows
        self._bid_to_row = {r["bid"]: idx for idx, r in enumerate(rows)}
        self.endResetModel()

    def mark_installed(self, bid, pages_count=None):
        idx = self._bid_to_row.get(int(bid))
        if idx is None:
            return
        r = self.rows[idx]
        r["installed"] = 1
        if pages_count:
            r["total_pages"] = int(pages_count)
        left = self.index(idx, 0)
        right = self.index(idx, len(self.HEADERS) - 1)
        self.dataChanged.emit(left, right)

    def rowCount(self, parent=C.QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=C.QModelIndex()):
        return len(self.HEADERS)

    def headerData(self, section, orientation, role=C.Qt.DisplayRole):
        if role == C.Qt.DisplayRole and orientation == C.Qt.Horizontal:
            if 0 <= section < len(self.HEADERS):
                return self.HEADERS[section]
        return None

    def data(self, index, role=C.Qt.DisplayRole):
        if not index.isValid():
            return None
        r = self.rows[index.row()]
        col = index.column()

        if role in (C.Qt.DisplayRole, C.Qt.ToolTipRole):
            if col == 0:
                return r["title"]
            if col == 1:
                return r["authors"]
            if col == 2:
                return r["volumes_label"]
            if col == 3:
                return r["category"]
            if col == 4:
                return r["editor_edition"]
            if col == 5:
                return str(r["total_pages"]) if r["total_pages"] else "—"
            if col == 6:
                return r["size_label"]
            if col == 7:
                return "✓ منصّب" if r["installed"] else "متاح للتنزيل"

        elif role == C.Qt.TextAlignmentRole:
            if col in (2, 5, 6, 7):
                return int(C.Qt.AlignCenter)
            return int(C.Qt.AlignRight | C.Qt.AlignVCenter)

        elif role == C.Qt.ForegroundRole:
            if col == 7:
                if r["installed"]:
                    return G.QBrush(G.QColor("#1b8a3d"))
                return G.QBrush(G.QColor("#1565c0"))

        elif role == self.ROLE_BID:
            return r["bid"]
        elif role == self.ROLE_INSTALLED:
            return r["installed"]
        elif role == self.ROLE_VOLS_COUNT:
            return r["volumes_count"]
        elif role == self.ROLE_SEARCH_TEXT:
            return r["search_blob"]

        return None


class WorksFilterProxy(C.QSortFilterProxyModel):
    def __init__(self, parent=None):
        super(WorksFilterProxy, self).__init__(parent)
        self.query = ""
        self.status_mode = 0   # 0: all, 1: not installed, 2: installed
        self.vols_mode = 0     # 0: all, 1: multi-volume only, 2: single-volume only

    def set_filters(self, query=None, status_mode=None, vols_mode=None):
        if query is not None:
            self.query = query.strip().lower()
        if status_mode is not None:
            self.status_mode = int(status_mode)
        if vols_mode is not None:
            self.vols_mode = int(vols_mode)
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row, source_parent):
        model = self.sourceModel()
        if not model or source_row >= len(model.rows):
            return False
        r = model.rows[source_row]
        if self.status_mode == 1 and r["installed"]:
            return False
        if self.status_mode == 2 and not r["installed"]:
            return False
        if self.vols_mode == 1 and r["volumes_count"] <= 1:
            return False
        if self.vols_mode == 2 and r["volumes_count"] > 1:
            return False
        if self.query:
            blob = r["search_blob"]
            for tok in self.query.split():
                if tok not in blob:
                    return False
        return True


class DownloadInstallThread(C.QThread):
    status_text = C.Signal(str)
    progress_changed = C.Signal(int, int)
    book_installed = C.Signal(int, str, int)
    book_failed = C.Signal(int, str, str)
    batch_finished = C.Signal(int, int, bool, list)

    def __init__(self, bids, all_pending=False, parent=None):
        super(DownloadInstallThread, self).__init__(parent)
        self.bids = [int(x) for x in (bids or [])]
        self.all_pending = bool(all_pending)
        self._proc = None
        self._stop_flag = False
        self.fatal_error = None

    def request_stop(self):
        self._stop_flag = True
        self.requestInterruption()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def run(self):
        installed_cnt = 0
        total_works = len(self.bids)
        failed = []
        try:
            py_exe, worker_script = indexer.get_worker_python_and_script()
            cmd = [py_exe, "-B", "-X", "utf8", worker_script, "download"]
            if self.all_pending:
                cmd.append("--all-pending")
            else:
                cmd.extend(["--bids", ",".join(str(b) for b in self.bids)])

            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"

            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                creationflags=creationflags,
            )

            while True:
                raw_line = self._proc.stdout.readline()
                if not raw_line:
                    break
                if self._stop_flag or self.isInterruptionRequested():
                    self.request_stop()
                    break

                line = raw_line.decode("utf-8", "replace").strip()
                if not line or not line.startswith("{"):
                    continue
                ev = json.loads(line)
                kind = ev.get("event")

                if kind == "start":
                    total_works = int(ev.get("total_works") or 0)
                    self.progress_changed.emit(0, max(1, total_works * 100))

                elif kind == "book_start":
                    w_idx = int(ev.get("work_index") or 1)
                    tot = max(1, int(ev.get("total_works") or total_works or 1))
                    v_cnt = int(ev.get("volumes_count") or 1)
                    title = ev.get("title") or ""
                    if v_cnt > 1:
                        self.status_text.emit(
                            "جاري تنزيل «{}» ({} مجلدات) — الكتاب {} من {}...".format(title, v_cnt, w_idx, tot)
                        )
                    else:
                        self.status_text.emit(
                            "جاري تنزيل «{}» — الكتاب {} من {}...".format(title, w_idx, tot)
                        )
                    self.progress_changed.emit((w_idx - 1) * 100, tot * 100)

                elif kind == "volume_progress":
                    w_idx = int(ev.get("work_index") or 1)
                    tot = max(1, int(ev.get("total_works") or total_works or 1))
                    done_v = int(ev.get("done_volumes") or 0)
                    v_cnt = max(1, int(ev.get("volumes_count") or 1))
                    title = ev.get("title") or ""
                    if v_cnt > 1:
                        self.status_text.emit(
                            "تنزيل «{}»: اكتمل {} من {} مجلدات (الكتاب {} من {})...".format(
                                title, done_v, v_cnt, w_idx, tot
                            )
                        )
                    pct = (w_idx - 1) * 100 + int(80.0 * done_v / v_cnt)
                    self.progress_changed.emit(pct, tot * 100)

                elif kind == "book_ready":
                    if self._stop_flag or self.isInterruptionRequested():
                        self.request_stop()
                        break
                    bid = int(ev["bid"])
                    title = ev.get("title") or ""
                    w_idx = int(ev.get("work_index") or 1)
                    tot = max(1, int(ev.get("total_works") or total_works or 1))
                    self.status_text.emit("جاري تنصيب وفهرسة «{}» داخل المكتبة...".format(title))
                    try:
                        pages_cnt = indexer.finalize_downloaded_work(
                            bid,
                            ev["staging_db"],
                            sids=ev.get("sids") or [],
                            refresh_ui=False,
                        )
                        installed_cnt += 1
                        self.book_installed.emit(bid, title, pages_cnt)
                        self.progress_changed.emit(w_idx * 100, tot * 100)
                    except Exception as idx_err:
                        err_s = str(idx_err)
                        failed.append([bid, title, err_s])
                        self.book_failed.emit(bid, title, err_s)

                elif kind == "book_error":
                    bid = int(ev.get("bid") or 0)
                    title = ev.get("title") or ""
                    err_s = ev.get("error") or "تعذر التنزيل"
                    failed.append([bid, title, err_s])
                    self.book_failed.emit(bid, title, err_s)

            if self._proc is not None:
                try:
                    self._proc.wait(timeout=5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass

            if installed_cnt > 0:
                try:
                    shamela_sync.refresh_shamela_ui_caches()
                except Exception:
                    pass

        except Exception:
            self.fatal_error = traceback.format_exc()

        self.batch_finished.emit(installed_cnt, total_works, bool(self._stop_flag), failed)


class InitialCatalogIndexDialog(W.QProgressDialog):
    def __init__(self, parent=None):
        super(InitialCatalogIndexDialog, self).__init__(
            "جاري تجهيز فهرس المكتبة لأول مرة...", None, 0, 100, parent
        )
        self.setWindowTitle("تجهيز الفهرس")
        self.setWindowModality(C.Qt.ApplicationModal)
        self.setAutoClose(False)
        self.setAutoReset(False)
        self.setMinimumDuration(0)
        self.worker = None

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            event.ignore()
        else:
            super(InitialCatalogIndexDialog, self).closeEvent(event)


def ensure_startup_index(main_window):
    idx_path = indexer.get_db_root() / "abl" / "index.json"
    if not idx_path.is_file():
        return
    try:
        with open(str(idx_path), "rb") as f:
            if json.loads(f.read().decode("utf-8-sig")).get("complete"):
                refresh_checkmark_toolbar_badge()
                return
    except Exception:
        pass

    dlg = InitialCatalogIndexDialog(main_window)

    class _IdxWorker(C.QThread):
        prog = C.Signal(int, int)

        def __init__(self, p):
            super(_IdxWorker, self).__init__(p)
            self.err = None

        def run(self):
            try:
                indexer.build_initial_lucene_catalog(
                    progress_cb=self.prog.emit,
                    stop_fn=self.isInterruptionRequested,
                )
            except Exception:
                self.err = traceback.format_exc()

    w = _IdxWorker(dlg)
    dlg.worker = w
    w.prog.connect(lambda n, tot: (dlg.setRange(0, max(1, tot)), dlg.setValue(n)))

    def _done():
        dlg.hide()
        if w.err:
            W.QMessageBox.critical(main_window, "خطأ في الفهرسة", w.err[-800:])
        else:
            shamela_sync.refresh_shamela_ui_caches()
            refresh_checkmark_toolbar_badge()
        dlg.deleteLater()

    w.finished.connect(_done)
    dlg.show()
    w.start()


def refresh_checkmark_toolbar_badge():
    """Update Shamela's top-left Checkmark (✓) button icon, tooltip, and badge count."""
    try:
        import across
        app = getattr(across.Across, "app", None)
        chain = getattr(app, "updates", None) if app is not None else None
        if chain is None:
            return
        total, inst, pending, vols = indexer.get_counts_summary()
        tip = "تنزيل وتنصيب كتب مكتبة أهل البيت — المنصّب: {} من {} كتاباً موحّداً".format(inst, total)
        chain.master_verified = True
        chain.update_icon = ":/icons/done.png"
        chain.update_visible = True
        chain.update_enabled = True
        chain.button_state = "ready"
        chain.update_description = tip
        chain.update_tip = tip
        chain.badge = None
        if hasattr(chain, "_changed"):
            chain._changed()
    except Exception:
        traceback.print_exc()


class AhlulbaytDownloadDialog(W.QDialog):
    def __init__(self, parent=None):
        super(AhlulbaytDownloadDialog, self).__init__(parent)
        self.main_window = parent
        self.worker = None
        self.setLayoutDirection(C.Qt.RightToLeft)
        self.setWindowTitle("تنزيل وتنصيب كتب مكتبة أهل البيت")
        self.resize(1060, 660)

        root_lay = W.QVBoxLayout(self)
        root_lay.setContentsMargins(12, 12, 12, 12)
        root_lay.setSpacing(8)

        # Summary header
        self.summary_lbl = W.QLabel("")
        font_b = self.summary_lbl.font()
        font_b.setBold(True)
        self.summary_lbl.setFont(font_b)
        root_lay.addWidget(self.summary_lbl)

        # Search & filter bar
        filter_lay = W.QHBoxLayout()
        self.search_edit = W.QLineEdit()
        self.search_edit.setPlaceholderText("بحث فوري بالعنوان أو المؤلف أو المحقق أو التصنيف...")
        self.search_edit.setClearButtonEnabled(True)
        filter_lay.addWidget(self.search_edit, 3)

        self.status_combo = W.QComboBox()
        self.status_combo.addItems([
            "كل الكتب",
            "غير المنصّبة (متاحة للتنزيل)",
            "المنصّبة في المكتبة",
        ])
        filter_lay.addWidget(self.status_combo, 1)

        self.vols_combo = W.QComboBox()
        self.vols_combo.addItems([
            "كل الإصدارات",
            "متعددة المجلدات والأجزاء فقط",
            "مجلد واحد فقط",
        ])
        filter_lay.addWidget(self.vols_combo, 1)
        root_lay.addLayout(filter_lay)

        # Unified works table
        self.model = UnifiedWorksModel(self)
        self.proxy = WorksFilterProxy(self)
        self.proxy.setSourceModel(self.model)

        self.table = W.QTableView()
        self.table.setModel(self.proxy)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setStretchLastSection(False)
        self.table.setColumnWidth(0, 290)
        self.table.setColumnWidth(1, 180)
        self.table.setColumnWidth(2, 130)
        self.table.setColumnWidth(3, 125)
        self.table.setColumnWidth(4, 140)
        self.table.setColumnWidth(5, 65)
        self.table.setColumnWidth(6, 70)
        self.table.setColumnWidth(7, 95)
        hdr.setSectionResizeMode(0, W.QHeaderView.Stretch)
        self.table.doubleClicked.connect(self._on_row_double_clicked)
        root_lay.addWidget(self.table, 1)

        # Action buttons
        btn_lay = W.QHBoxLayout()
        self.btn_dl_selected = W.QPushButton("تنزيل وتنصيب المحدد")
        self.btn_dl_all = W.QPushButton("تنزيل وتنصيب جميع الكتب")
        self.btn_stop = W.QPushButton("إيقاف مؤقت")
        self.btn_open_book = W.QPushButton("فتح الكتاب في المكتبة")
        self.btn_stop.setEnabled(False)

        self.btn_dl_selected.clicked.connect(self.download_selected)
        self.btn_dl_all.clicked.connect(self.download_all_books)
        self.btn_stop.clicked.connect(self.stop_download)
        self.btn_open_book.clicked.connect(self.open_selected_book)

        for b in (self.btn_dl_selected, self.btn_dl_all, self.btn_stop, self.btn_open_book):
            b.setMinimumHeight(32)
            btn_lay.addWidget(b)
        root_lay.addLayout(btn_lay)

        # Progress bar & status
        self.progress_bar = W.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root_lay.addWidget(self.progress_bar)

        self.status_lbl = W.QLabel("حدّد كتاباً (أو عدة كتب) للتنزيل والتنصيب الفوري، أو اختر «تنزيل وتنصيب جميع الكتب».")
        self.status_lbl.setWordWrap(True)
        root_lay.addWidget(self.status_lbl)

        self.search_edit.textChanged.connect(self._apply_filters)
        self.status_combo.currentIndexChanged.connect(self._apply_filters)
        self.vols_combo.currentIndexChanged.connect(self._apply_filters)

        W.QApplication.instance().aboutToQuit.connect(self._shutdown_worker)
        self.reload_catalog()

    def _apply_filters(self, *_):
        self.proxy.set_filters(
            query=self.search_edit.text(),
            status_mode=self.status_combo.currentIndex(),
            vols_mode=self.vols_combo.currentIndex(),
        )
        self._update_summary_header()

    def _update_summary_header(self):
        total, inst, pending, vols = indexer.get_counts_summary()
        shown = self.proxy.rowCount()
        self.summary_lbl.setText(
            "إجمالي الكتب الموحّدة: {} كتاباً ({} مجلد/جزء)   •   المنصّبة: {}   •   المتاحة للتنزيل: {}   •   المعروض: {}".format(
                total, vols, inst, pending, shown
            )
        )

    def reload_catalog(self):
        bpath = indexer.get_bridge_db_path()
        if not bpath.is_file():
            self.status_lbl.setText("قاعدة فهرس كتب أهل البيت غير موجودة.")
            return
        uri = bpath.resolve().as_uri() + "?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=15.0)
        try:
            q = (
                "SELECT bid, title, authors_text, researchers_text, edition_text, "
                "volumes_count, volumes_label, category_text, total_pages, total_bytes, installed "
                "FROM works ORDER BY source_order, bid"
            )
            rows = []
            for (
                bid,
                title,
                authors,
                researchers,
                edition,
                v_cnt,
                v_lbl,
                cat,
                pages,
                t_bytes,
                inst,
            ) in con.execute(q):
                ed_parts = [x for x in (researchers, edition) if x and x.strip()]
                ed_str = " — ".join(ed_parts) if ed_parts else "—"
                blob = " ".join([title or "", authors or "", ed_str, cat or "", v_lbl or ""]).lower()
                rows.append({
                    "bid": int(bid),
                    "title": title or "",
                    "authors": authors or "",
                    "editor_edition": ed_str,
                    "volumes_count": int(v_cnt or 1),
                    "volumes_label": v_lbl or "مجلد واحد",
                    "category": cat or "",
                    "total_pages": int(pages or 0),
                    "total_bytes": int(t_bytes or 0),
                    "size_label": _format_size(t_bytes),
                    "installed": int(inst or 0),
                    "search_blob": blob,
                })
            self.model.set_rows(rows)
            self._update_summary_header()
        finally:
            con.close()

    def _selected_rows(self):
        sel = self.table.selectionModel().selectedRows()
        out = []
        for idx in sel:
            src_idx = self.proxy.mapToSource(idx)
            if src_idx.isValid():
                out.append(self.model.rows[src_idx.row()])
        return out

    def _on_row_double_clicked(self, proxy_idx):
        if not proxy_idx.isValid():
            return
        src_idx = self.proxy.mapToSource(proxy_idx)
        if not src_idx.isValid():
            return
        row = self.model.rows[src_idx.row()]
        if row["installed"]:
            self._open_book_in_shamela(row["bid"])
        elif not self.worker:
            self._start_download([row["bid"]], all_pending=False)

    def open_selected_book(self):
        rows = self._selected_rows()
        if not rows:
            W.QMessageBox.information(self, "فتح كتاب", "حدّد كتاباً منصّباً لفتحه في المكتبة.")
            return
        inst_rows = [r for r in rows if r["installed"]]
        if not inst_rows:
            W.QMessageBox.information(
                self,
                "الكتاب غير منصّب بعد",
                "الكتاب المحدد لم يُنزَّل بعد. اضغط «تنزيل وتنصيب المحدد» لتنصيبه أولاً.",
            )
            return
        self._open_book_in_shamela(inst_rows[0]["bid"])

    def _open_book_in_shamela(self, bid):
        try:
            import across
            win = self.main_window
            if win is None and getattr(across.Across, "active_main_window", None) is not None:
                win = across.Across.active_main_window
            if win is not None and hasattr(win, "showBook"):
                win.showBook(int(bid))
                win.raise_()
                win.activateWindow()
        except Exception:
            traceback.print_exc()

    def download_selected(self):
        if self.worker:
            return
        rows = self._selected_rows()
        if not rows:
            W.QMessageBox.warning(self, "تحديد الكتاب", "يرجى تحديد كتاب واحد أو أكثر للتنزيل والتنصيب.")
            return
        pending_bids = [r["bid"] for r in rows if not r["installed"]]
        if not pending_bids:
            W.QMessageBox.information(
                self,
                "منصّب مسبقاً",
                "الكتاب المحدد منصّب بالفعل وجاهز للقراءة والبحث داخل المكتبة.",
            )
            return
        self._start_download(pending_bids, all_pending=False)

    def download_all_books(self):
        if self.worker:
            return
        total, inst, pending, _ = indexer.get_counts_summary()
        if pending <= 0:
            W.QMessageBox.information(self, "مكتمل", "جميع كتب مكتبة أهل البيت منصّبة بالفعل في المكتبة.")
            return
        ans = W.QMessageBox.question(
            self,
            "تنزيل وتنصيب جميع الكتب",
            "سيتم تنزيل وتنصيب جميع الكتب المتبقية ({} كتاباً موحّداً بجميع مجلداتها) تباعاً داخل المكتبة.\n"
            "يمكنك الإيقاف المؤقت في أي وقت واستئناف التنزيل لاحقاً دون فقدان ما تم تنصيبه.\n\nهل تريد البدء الآن؟".format(pending),
            W.QMessageBox.Yes | W.QMessageBox.No,
            W.QMessageBox.Yes,
        )
        if ans == W.QMessageBox.Yes:
            self._start_download([], all_pending=True)

    def _start_download(self, bids, all_pending=False):
        self.btn_dl_selected.setEnabled(False)
        self.btn_dl_all.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setRange(0, 0)
        self.status_lbl.setText("جاري الاتصال بخادم الكتب وبدء التنزيل...")

        self.worker = DownloadInstallThread(bids, all_pending=all_pending, parent=self)
        self.worker.status_text.connect(self.status_lbl.setText, C.Qt.QueuedConnection)
        self.worker.progress_changed.connect(self._on_progress, C.Qt.QueuedConnection)
        self.worker.book_installed.connect(self._on_book_installed, C.Qt.QueuedConnection)
        self.worker.book_failed.connect(self._on_book_failed, C.Qt.QueuedConnection)
        self.worker.batch_finished.connect(self._on_batch_finished, C.Qt.QueuedConnection)
        self.worker.start()

    def _on_progress(self, val, total):
        self.progress_bar.setRange(0, max(1, int(total)))
        self.progress_bar.setValue(min(int(val), max(1, int(total))))

    def _on_book_installed(self, bid, title, pages_cnt):
        self.model.mark_installed(bid, pages_cnt)
        self._update_summary_header()
        refresh_checkmark_toolbar_badge()
        self.status_lbl.setText("تم تنصيب وفهرسة «{}» بنجاح ({} صفحة).".format(title, pages_cnt))

    def _on_book_failed(self, bid, title, err_msg):
        self.status_lbl.setText("تعذر تنزيل «{}»: {}".format(title, err_msg))

    def _on_batch_finished(self, installed_cnt, total_works, was_stopped, failed_list):
        w = self.worker
        self.worker = None
        self.btn_dl_selected.setEnabled(True)
        self.btn_dl_all.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if (installed_cnt > 0 and not failed_list and not was_stopped) else 0)
        self._update_summary_header()
        refresh_checkmark_toolbar_badge()

        fatal = getattr(w, "fatal_error", None)
        if w is not None:
            w.deleteLater()

        if fatal:
            self.status_lbl.setText("حدث خطأ أثناء التنزيل.")
            W.QMessageBox.critical(self, "خطأ في التنزيل", fatal[-800:])
            return

        if was_stopped:
            msg = "تم إيقاف التنزيل مؤقتاً. تم تنصيب {} كتاباً بنجاح ويمكنك الاستئناف في أي وقت.".format(installed_cnt)
            self.status_lbl.setText(msg)
            return

        if failed_list and installed_cnt == 0:
            first_err = failed_list[0][2] if len(failed_list[0]) > 2 else ""
            msg = "تعذر تنزيل الكتب المحددة ({} خطأ). تحقق من الاتصال بالإنترنت.\n{}".format(
                len(failed_list), first_err
            )
            self.status_lbl.setText(msg)
            W.QMessageBox.warning(self, "تنبيه التنزيل", msg)
        else:
            msg = "اكتمل تنزيل وتنصيب {} كتاباً داخل المكتبة بنجاح.".format(installed_cnt)
            if failed_list:
                msg += " (تعذر تنزيل {} كتاب)".format(len(failed_list))
            self.status_lbl.setText(msg)
            if total_works == 1 and installed_cnt == 1:
                W.QMessageBox.information(self, "اكتمل التنصيب", msg)

    def stop_download(self):
        if self.worker and self.worker.isRunning():
            self.btn_stop.setEnabled(False)
            self.status_lbl.setText("جاري إيقاف التنزيل وحفظ التقدم...")
            self.worker.request_stop()

    def _shutdown_worker(self):
        if self.worker and self.worker.isRunning():
            self.worker.request_stop()
            self.worker.wait(4000)

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            ans = W.QMessageBox.question(
                self,
                "تنزيل جارٍ",
                "يوجد تنزيل جارٍ حالياً. هل تريد إيقافه مؤقتاً وإغلاق النافذة؟",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            if ans != W.QMessageBox.Yes:
                event.ignore()
                return
            self._shutdown_worker()
        super(AhlulbaytDownloadDialog, self).closeEvent(event)
