# -*- coding: utf-8 -*-
"""Shamela-Native «إضافة كتب» UI (Single Book, Batch Folder PDF Import, PDF -> TXT, & Layer 3 Review).

Strictly adheres to Shamela v4's native visual identity, RTL layout, fonts, palette,
and CustomDialog base class (Python 3.7 + PySide2 compatible).
Upgraded with:
  - GPU Turbo Dual-Slot + Flash Attention status & telemetry
  - Zero-False-Positive Manuscript Facsimile Auto-Skip toggle (synced with `ocr_tuning.json`)
  - High-Speed Warm-GPU Batch Folder PDF Import («إضافة مجلد كتب PDF دفعة واحدة»)
"""
from __future__ import print_function

import io
import json
import os
import re
import subprocess
import threading
import time

from qtpy.QtCore import Qt, Signal, QObject
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import customs
from shamela_ext import shamela_sync, txt_ingestor

OCR_MODES = (
    ("smart_hybrid", "تلقائي هجين ذكي (الأولوية للسرعة مع تدقيق الصفحات الصعبة)"),
    ("vlm_max", "دقة قصوى للخطوط المعقدة والتشكيل الكامل (Nuqta لكل صفحة قابلة للقراءة)"),
    ("cpu_fast", "سريع اقتصادي (CPU متعدد الأنوية فقط — Qalam + Waraqa)"),
)

_METHOD_LABELS_AR = {
    "qalam": "Qalam الرقمي",
    "pdf": "طبقة PDF رقمية",
    "waraqa": "Waraqa ONNX السريع",
    "ocr": "OCR القياسي",
    "hybrid_vlm": "هجين Waraqa + Nuqta-4B",
    "nuqta_vlm": "Nuqta-4B VLM المتقدم",
    "skipped_manuscript": "صورة مخطوطة توثيقية — تم التجاوز",
    "blank": "صفحة فارغة",
}

_NATURAL_SORT_RE = re.compile(r"([0-9٠-٩]+)")
_ARABIC_INDIC_MAP = {
    ord(u"٠"): u"0",
    ord(u"١"): u"1",
    ord(u"٢"): u"2",
    ord(u"٣"): u"3",
    ord(u"٤"): u"4",
    ord(u"٥"): u"5",
    ord(u"٦"): u"6",
    ord(u"٧"): u"7",
    ord(u"٨"): u"8",
    ord(u"٩"): u"9",
}
_EDITION_VOLUME_PATTERNS = (
    re.compile(
        r"^(?P<title>.+?)\s*[-–—_،,]\s*(?P<part>(?:الجزء|جزء|ج|المجلد|مجلد|مج|القسم|قسم|الطبعة|ط)\s*[0-9٠-٩A-Za-zأ-ي].*)$",
        re.UNICODE,
    ),
    re.compile(
        r"^(?P<title>.+?)\s*[\(\[\{]\s*(?P<part>(?:الجزء|جزء|ج|المجلد|مجلد|مج|القسم|قسم|الطبعة|ط)\s*[0-9٠-٩A-Za-zأ-ي][^)\]\}]*)\s*[\)\]\}]$",
        re.UNICODE,
    ),
)


def _natural_sort_key(path_str):
    norm = os.path.normcase(str(path_str)).translate(_ARABIC_INDIC_MAP)
    parts = _NATURAL_SORT_RE.split(norm)
    key = []
    for p in parts:
        if p.isdigit():
            key.append((0, int(p)))
        else:
            key.append((1, p))
    return key


def _parse_filename_metadata(pdf_path, folder_root="", infer_author_from_subfolder=False):
    """Derive clean default `(title, edition_or_part, author)` from file/subfolder names without inventing facts."""
    stem = os.path.splitext(os.path.basename(str(pdf_path)))[0]
    clean = re.sub(r"\s+", " ", stem.replace("_", " ")).strip(" -–—\t")
    if not clean:
        clean = stem or "كتاب بدون عنوان"

    title = clean
    edition = ""
    for pat in _EDITION_VOLUME_PATTERNS:
        m = pat.match(clean)
        if m:
            cand_t = (m.group("title") or "").strip(" -–—")
            cand_p = (m.group("part") or "").strip(" -–—")
            if len(cand_t) >= 2 and cand_p:
                title = cand_t
                edition = cand_p
                break

    author = ""
    if infer_author_from_subfolder and folder_root:
        try:
            rel_dir = os.path.relpath(os.path.dirname(os.path.abspath(pdf_path)), os.path.abspath(folder_root))
            if rel_dir and rel_dir != "." and not rel_dir.startswith(".."):
                first_seg = rel_dir.replace("\\", "/").split("/")[0].strip()
                if first_seg and first_seg != ".":
                    author = re.sub(r"\s+", " ", first_seg.replace("_", " ")).strip()
        except Exception:
            author = ""

    return title, edition, author


def _scan_folder_pdfs(folder_path, include_subfolders=True):
    """Discover all `.pdf` files inside `folder_path` ordered naturally."""
    root_abs = os.path.abspath(str(folder_path))
    found = []
    if not os.path.isdir(root_abs):
        return found
    if include_subfolders:
        for dirpath, dirnames, filenames in os.walk(root_abs):
            dirnames[:] = sorted(
                [d for d in dirnames if not d.startswith(".") and d.lower() not in ("__pycache__", "$recycle.bin")],
                key=_natural_sort_key,
            )
            for fn in filenames:
                if fn.lower().endswith(".pdf") and not fn.startswith("~$"):
                    full_p = os.path.join(dirpath, fn)
                    if os.path.isfile(full_p):
                        found.append(full_p)
    else:
        for fn in os.listdir(root_abs):
            if fn.lower().endswith(".pdf") and not fn.startswith("~$"):
                full_p = os.path.join(root_abs, fn)
                if os.path.isfile(full_p):
                    found.append(full_p)
    found.sort(key=_natural_sort_key)
    return found


def _inspect_pdf_file(pdf_path):
    """Validate that `pdf_path` is a readable, non-encrypted, non-empty PDF and return `(ok, page_count, error_ar)`."""
    try:
        if not os.path.isfile(pdf_path):
            return False, 0, "الملف غير موجود"
        if os.path.getsize(pdf_path) < 64:
            return False, 0, "ملف فارغ أو تالف (0 بايت)"
        import fitz
        doc = fitz.open(str(pdf_path))
        try:
            if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
                return False, 0, "ملف محمي بكلمة مرور"
            pc = int(doc.page_count or 0)
            if pc <= 0:
                return False, 0, "لا يحتوي على صفحات"
            return True, pc, ""
        finally:
            doc.close()
    except Exception as exc:
        return False, 0, "ملف PDF تالف ({})".format(str(exc)[:60])


def _ext_python_exe():
    home = shamela_sync.get_shamela_home()
    return os.path.join(home, "ext_runtime", "python", "python.exe")


def _tuning_json_path():
    home = shamela_sync.get_shamela_home()
    return os.path.join(home, "ext_runtime", "ocr_core", "ocr_tuning.json")


def _read_skip_manuscripts_default():
    p = _tuning_json_path()
    if os.path.isfile(p):
        try:
            with io.open(p, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            ms = data.get("manuscript_filter") or {}
            if "enabled" in ms:
                return bool(ms["enabled"])
        except Exception:
            pass
    return True


def _persist_skip_manuscripts_setting(enabled):
    p = _tuning_json_path()
    if not os.path.isdir(os.path.dirname(p)):
        return
    try:
        data = {}
        if os.path.isfile(p):
            with io.open(p, "r", encoding="utf-8-sig") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
        ms = data.get("manuscript_filter")
        if not isinstance(ms, dict):
            ms = {}
        ms["enabled"] = bool(enabled)
        data["manuscript_filter"] = ms
        tmp_p = p + ".tmp"
        with io.open(tmp_p, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False, indent=2) + u"\n")
        if hasattr(os, "replace"):
            os.replace(tmp_p, p)
        else:
            if os.path.exists(p):
                os.remove(p)
            os.rename(tmp_p, p)
    except Exception:
        pass


def _clean_subproc_env():
    env = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if not ku.startswith("PYTHON") and ku not in ("TCL_LIBRARY", "TK_LIBRARY"):
            env[k] = v
    env["PYTHONUTF8"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    return env


def _pdf_page_count(pdf_path):
    ok, pc, _ = _inspect_pdf_file(pdf_path)
    return pc if ok else None


def _worker_limits():
    try:
        with io.open(_tuning_json_path(), "r", encoding="utf-8-sig") as f:
            gpu = json.load(f)["gpu_acceleration"]
        return (max(120, min(7200, int(gpu.get("worker_stall_timeout_sec", 900)))),
                max(0, min(5, int(gpu.get("worker_restart_limit", 2)))))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return 900, 2


def _worker_attempt(cmd, env, timeout):
    """Read both pipes concurrently. Only structured progress resets the deadline."""
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    last = [time.monotonic()]
    stopped = threading.Event()
    stalled = threading.Event()
    tail = bytearray()

    def drain():
        with proc.stderr:
            for chunk in iter(lambda: proc.stderr.read1(4096), b""):
                tail.extend(chunk)
                del tail[:-2048]

    def watch():
        while not stopped.wait(min(2.0, timeout / 4.0)):
            if proc.poll() is not None:
                return
            if time.monotonic() - last[0] >= timeout:
                stalled.set()
                proc.kill()
                return

    log_thread = threading.Thread(target=drain, daemon=True)
    log_thread.start()
    threading.Thread(target=watch, daemon=True).start()
    try:
        with proc.stdout:
            for raw in proc.stdout:
                try:
                    evt = json.loads(raw.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if isinstance(evt, dict) and evt.get("event"):
                    last[0] = time.monotonic()
                    yield evt
        rc = proc.wait()
    finally:
        stopped.set()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        log_thread.join(timeout=2)
    detail = "تجاوز مهلة التقدم" if stalled.is_set() else tail.decode("utf-8", errors="replace")[-300:]
    return rc, detail


def _run_worker_events(cmd, stop_file):
    """Resume unfinished jobs after a native crash or a stall, never after a user pause."""
    timeout, limit = _worker_limits()
    batch = "--job-ids" in cmd
    pos = cmd.index("--job-ids" if batch else "--job-id") + 1
    pending = cmd[pos].split(",")
    retries = 0
    while pending:
        attempt = list(cmd)
        attempt[pos] = ",".join(pending)
        env = _clean_subproc_env()
        if retries:
            env["SHAMELA_OCR_GPU_PROFILE"] = "conservative"
        terminal = False
        current = None
        stream = _worker_attempt(attempt, env, timeout)
        try:
            while True:
                try:
                    evt = next(stream)
                except StopIteration as end:
                    rc, detail = end.value
                    break
                kind = evt["event"]
                jid = str(evt.get("job_id", ""))
                if kind in ("started", "batch_job_starting"):
                    current = jid
                if kind == "page_done":
                    retries = 0
                if kind in ("completed", "error") and jid in pending:
                    pending.remove(jid)
                    retries = 0
                    current = None
                if kind in (("batch_completed", "batch_paused") if batch else ("paused", "completed", "error")):
                    terminal = True
                yield evt
        finally:
            stream.close()
        if terminal or not pending:
            return
        message = "توقف عامل التحويل ({}). {}".format(rc, detail)
        if os.path.exists(stop_file):
            raise RuntimeError(message + " حُفظت الصفحات المكتملة للاستئناف.")
        if retries >= limit:
            if batch and current in pending:
                pending.remove(current)
                yield {"event": "error", "job_id": int(current), "message": message}
                retries = 0
                continue
            raise RuntimeError(message)
        retries += 1
        yield {"event": "recovering", "job_id": int(pending[0]),
               "message": "استئناف تلقائي من آخر صفحة محفوظة، محاولة {} من {}".format(retries, limit)}


class _WorkerSignals(QObject):
    prepared = Signal(str, int, str)
    progress = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)
    paused = Signal(dict)


class _FolderScanSignals(QObject):
    failed = Signal(str)
    progress = Signal(int, int, str)
    finished = Signal(list)


class _BatchWorkerSignals(QObject):
    job_event = Signal(dict)
    worker_exited = Signal(int, str)


class _HardwareProbeSignals(QObject):
    probed = Signal(dict)


class Layer3ReviewDialog(customs.CustomDialog):
    """Lightweight, non-destructive Layer 3 spell-correction & review window."""

    def __init__(self, parent, book_uid, on_resync_callback=None):
        super(Layer3ReviewDialog, self).__init__(
            parent, fixed=False, geometry_name="shamela_ext_layer3_review", icon=":/icons/annotation.png"
        )
        self.book_uid = book_uid
        self.on_resync_callback = on_resync_callback
        self.store = shamela_sync.get_layers_store()
        self.setLayoutDirection(Qt.RightToLeft)
        self.setWindowTitle("مراجعة التصحيحات الإملائية (الطبقة الثالثة غير الإتلافية)")
        self.resize(780, 480)
        self._build_ui()
        self._reload()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        top_bar = QHBoxLayout()
        self.chk_enabled = QCheckBox("تفعيل طبقة التصحيح الإملائي لهذا الكتاب (عند التعطيل يُسترجع النص الخام فوراً دون إعادة OCR)")
        self.chk_enabled.clicked.connect(self._toggle_layer3)
        top_bar.addWidget(self.chk_enabled)
        top_bar.addStretch(1)
        self.lbl_summary = QLabel("")
        top_bar.addWidget(self.lbl_summary)
        layout.addLayout(top_bar)

        self.table = QTableWidget(0, 6, self)
        self.table.setLayoutDirection(Qt.RightToLeft)
        self.table.setHorizontalHeaderLabels(["#", "الصفحة", "النص الخام (قبل)", "التصحيح (بعد)", "الحالة", "السبب والمرجع"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.Stretch)
        layout.addWidget(self.table, 1)

        btns = QHBoxLayout()
        self.btn_approve = QPushButton("اعتماد المحدد")
        self.btn_undo_one = QPushButton("التراجع عن المحدد")
        self.btn_undo_all = QPushButton("التراجع عن جميع التصحيحات")
        self.btn_close = QPushButton("إغلاق")

        self.btn_approve.clicked.connect(self._approve_selected)
        self.btn_undo_one.clicked.connect(self._undo_selected)
        self.btn_undo_all.clicked.connect(self._undo_all)
        self.btn_close.clicked.connect(self.close)

        btns.addWidget(self.btn_approve)
        btns.addWidget(self.btn_undo_one)
        btns.addWidget(self.btn_undo_all)
        btns.addStretch(1)
        btns.addWidget(self.btn_close)
        layout.addLayout(btns)

    def _status_ar(self, st):
        return {
            "approved": "معتمد",
            "proposed": "مقترح",
            "needs_review": "تحتاج مراجعة",
            "undone": "تم التراجع",
            "rejected": "مرفوض",
        }.get(st, st)

    def _reload(self):
        summary = self.store.get_book_layer_summary(self.book_uid)
        self.chk_enabled.setChecked(bool(summary["layer3_enabled"]))
        patches = self.store.list_patches(self.book_uid)
        self.table.setRowCount(len(patches))
        for r, p in enumerate(patches):
            items = [
                str(p["patch_id"]),
                str(p["page_no"]),
                p["before_text"],
                p["after_text"],
                self._status_ar(p["status"]),
                "{} [{}]".format(p["reason"], p["page_verify_ref"]),
            ]
            for c, val in enumerate(items):
                it = QTableWidgetItem(val)
                it.setData(Qt.UserRole, int(p["patch_id"]))
                self.table.setItem(r, c, it)
        p_counts = summary.get("patches") or {}
        self.lbl_summary.setText(
            "معتمد: {} | تحتاج مراجعة: {} | مقترح: {}".format(
                p_counts.get("approved", 0),
                p_counts.get("needs_review", 0),
                p_counts.get("proposed", 0),
            )
        )

    def _selected_patch_ids(self):
        ids = set()
        for idx in self.table.selectionModel().selectedRows():
            it = self.table.item(idx.row(), 0)
            if it:
                ids.add(int(it.data(Qt.UserRole)))
        return sorted(ids)

    def _apply_resync(self):
        src = self.store.get_layer1_source(self.book_uid)
        if src and src.get("shamela_book_id"):
            shamela_sync.resync_book_after_layer3_change(self.book_uid)
        if self.on_resync_callback:
            self.on_resync_callback(self.book_uid)
        self._reload()

    def _toggle_layer3(self):
        enabled = self.chk_enabled.isChecked()
        self.store.set_book_layer3_enabled(self.book_uid, enabled)
        self._apply_resync()

    def _approve_selected(self):
        for pid in self._selected_patch_ids():
            self.store.set_patch_status(pid, "approved")
        self._apply_resync()

    def _undo_selected(self):
        for pid in self._selected_patch_ids():
            self.store.undo_patch(pid)
        self._apply_resync()

    def _undo_all(self):
        self.store.undo_all_patches(self.book_uid)
        self._apply_resync()


class AddBooksDialog(customs.CustomDialog):
    """Shamela-native «إضافة كتب» dialog with Single Book, Warm-GPU Batch Folder Import, & PDF->TXT."""

    # Column indices for the Batch Folder PDF table
    _COL_CHECK = 0
    _COL_TITLE = 1
    _COL_EDITION = 2
    _COL_AUTHOR = 3
    _COL_PAGES = 4
    _COL_STATUS = 5

    def __init__(self, parent=None):
        super(AddBooksDialog, self).__init__(
            parent, fixed=False, geometry_name="shamela_ext_add_books", icon=":/icons/open_book.png"
        )
        self.main_window = parent
        self.store = shamela_sync.get_layers_store()
        self._stop_file = None
        self._running = False
        self._scanning_folder = False
        self._last_conv_uid = None
        self._last_conv_txt = None
        self._last_import_uid = None
        self._last_import_book_id = None
        self._hw_info = None
        self._syncing_chk = False
        self._skip_ms_default = _read_skip_manuscripts_default()

        # Batch folder state
        self._batch_entries = []
        self._batch_job_to_row = {}
        self._batch_row_done_pages = {}
        self._batch_total_target_pages = 0
        self._batch_target_rows = []
        self._batch_indexed_count = 0
        self._batch_failed_count = 0
        self._batch_snapshot_done = False

        self.setLayoutDirection(Qt.RightToLeft)
        self.setWindowTitle("إضافة كتب")
        self.resize(840, 610)
        self._build_ui()
        self._probe_hardware_async()

    def _populate_ocr_mode_combo(self, combo):
        combo.setLayoutDirection(Qt.RightToLeft)
        for mode_code, mode_label in OCR_MODES:
            combo.addItem(mode_label, mode_code)
        combo.setCurrentIndex(0)
        combo.currentIndexChanged.connect(self._refresh_hw_banner)

    def _on_skip_ms_toggled(self, checked):
        if self._syncing_chk:
            return
        self._syncing_chk = True
        try:
            self._skip_ms_default = bool(checked)
            for attr in ("chk_imp_skip_ms", "chk_batch_skip_ms", "chk_conv_skip_ms"):
                chk = getattr(self, attr, None)
                if chk is not None:
                    chk.setChecked(bool(checked))
            _persist_skip_manuscripts_setting(bool(checked))
            self._refresh_hw_banner()
        finally:
            self._syncing_chk = False

    def _set_busy_controls_locked(self, busy):
        """Prevent starting conflicting single/batch/convert jobs simultaneously."""
        self.btn_imp_start.setEnabled(not busy)
        self.btn_conv_start.setEnabled(not busy)
        self.btn_batch_pick_dir.setEnabled(not busy and not self._scanning_folder)
        self.btn_batch_rescan.setEnabled(not busy and not self._scanning_folder and bool(self.ed_batch_dir.text().strip()))
        self.btn_batch_select_all.setEnabled(not busy and not self._scanning_folder and len(self._batch_entries) > 0)
        self.btn_batch_clear_sel.setEnabled(not busy and not self._scanning_folder and len(self._batch_entries) > 0)
        self.chk_batch_subfolders.setEnabled(not busy and not self._scanning_folder)
        self.chk_batch_subfolder_author.setEnabled(not busy and not self._scanning_folder)
        self.btn_batch_start.setEnabled(not busy and not self._scanning_folder and
                                        any(e.get("checked") and e.get("valid") for e in self._batch_entries))

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget(self)
        self.tabs.setLayoutDirection(Qt.RightToLeft)

        self.tab_import = QWidget()
        self._build_import_tab(self.tab_import)
        self.tabs.addTab(self.tab_import, "إضافة كتاب إلى المكتبة (PDF / TXT)")

        self.tab_batch = QWidget()
        self._build_batch_folder_tab(self.tab_batch)
        self.tabs.addTab(self.tab_batch, "إضافة مجلد كتب PDF دفعة واحدة")

        self.tab_convert = QWidget()
        self._build_convert_tab(self.tab_convert)
        self.tabs.addTab(self.tab_convert, "تحويل PDF إلى TXT")

        self.tabs.currentChanged.connect(self._refresh_hw_banner)
        root.addWidget(self.tabs, 1)

        hw_frame = QFrame(self)
        hw_frame.setFrameShape(QFrame.StyledPanel)
        hw_lay = QHBoxLayout(hw_frame)
        hw_lay.setContentsMargins(8, 5, 8, 5)
        self.lbl_hw_banner = QLabel("حالة محرك التحويل: جاري فحص الجاهزية وتسريع GPU Vulkan Turbo...")
        self.lbl_hw_banner.setWordWrap(True)
        hw_lay.addWidget(self.lbl_hw_banner, 1)
        root.addWidget(hw_frame)

    def _build_import_tab(self, page):
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("نوع المصدر:"))
        self.rb_pdf = QRadioButton("ملف PDF")
        self.rb_txt = QRadioButton("ملف TXT")
        self.rb_pair = QRadioButton("ملف PDF مع ملف TXT مطابق")
        self.rb_pdf.setChecked(True)
        for rb in (self.rb_pdf, self.rb_txt, self.rb_pair):
            rb.toggled.connect(self._update_import_fields)
            mode_row.addWidget(rb)
        mode_row.addStretch(1)
        lay.addLayout(mode_row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(7)

        self.lbl_imp_pdf = QLabel("ملف PDF:")
        self.ed_imp_pdf = QLineEdit()
        self.ed_imp_pdf.setReadOnly(True)
        self.btn_imp_pdf = QPushButton("اختيار...")
        self.btn_imp_pdf.clicked.connect(self._pick_import_pdf)
        grid.addWidget(self.lbl_imp_pdf, 0, 0)
        grid.addWidget(self.ed_imp_pdf, 0, 1, 1, 3)
        grid.addWidget(self.btn_imp_pdf, 0, 4)

        self.lbl_imp_txt = QLabel("ملف TXT:")
        self.ed_imp_txt = QLineEdit()
        self.ed_imp_txt.setReadOnly(True)
        self.btn_imp_txt = QPushButton("اختيار...")
        self.btn_imp_txt.clicked.connect(self._pick_import_txt)
        grid.addWidget(self.lbl_imp_txt, 1, 0)
        grid.addWidget(self.ed_imp_txt, 1, 1, 1, 3)
        grid.addWidget(self.btn_imp_txt, 1, 4)

        self.lbl_imp_ocr_mode = QLabel("دقة التحويل:")
        self.cmb_imp_ocr_mode = QComboBox()
        self._populate_ocr_mode_combo(self.cmb_imp_ocr_mode)
        grid.addWidget(self.lbl_imp_ocr_mode, 2, 0)
        grid.addWidget(self.cmb_imp_ocr_mode, 2, 1, 1, 4)

        self.chk_imp_skip_ms = QCheckBox(
            "تجاوز صفحات صور المخطوطات التوثيقية تلقائياً"
        )
        self.chk_imp_skip_ms.setChecked(self._skip_ms_default)
        self.chk_imp_skip_ms.toggled.connect(self._on_skip_ms_toggled)
        grid.addWidget(self.chk_imp_skip_ms, 3, 1, 1, 4)

        grid.addWidget(QLabel("اسم الكتاب:"), 4, 0)
        self.ed_title = QLineEdit()
        self.ed_title.setPlaceholderText("يُستخلص تلقائياً من اسم الملف مع إمكانية التعديل")
        grid.addWidget(self.ed_title, 4, 1, 1, 4)

        grid.addWidget(QLabel("التصنيف:"), 5, 0)
        self.cmb_cat = QComboBox()
        for cid, cname in shamela_sync.get_categories():
            self.cmb_cat.addItem(cname, cid)
        idx_default = self.cmb_cat.findData(39)
        if idx_default >= 0:
            self.cmb_cat.setCurrentIndex(idx_default)
        grid.addWidget(self.cmb_cat, 5, 1, 1, 2)

        grid.addWidget(QLabel("الطبعة / الجزء:"), 5, 3)
        self.ed_edition = QLineEdit()
        self.ed_edition.setPlaceholderText("اختياري")
        grid.addWidget(self.ed_edition, 5, 4)

        grid.addWidget(QLabel("المؤلف:"), 6, 0)
        self.ed_author = QLineEdit()
        self.ed_author.setPlaceholderText("اختياري (لا تُختلق بيانات ناقصة)")
        grid.addWidget(self.ed_author, 6, 1, 1, 2)

        grid.addWidget(QLabel("وفاة المؤلف (هـ):"), 6, 3)
        self.ed_death = QLineEdit()
        self.ed_death.setPlaceholderText("اختياري")
        grid.addWidget(self.ed_death, 6, 4)

        lay.addLayout(grid)

        self.prog_imp = QProgressBar()
        self.prog_imp.setRange(0, 100)
        self.prog_imp.setValue(0)
        lay.addWidget(self.prog_imp)

        self.lbl_imp_status = QLabel("جاهز لإضافة الكتاب ومزامنته مع فهارس المكتبة الشاملة.")
        self.lbl_imp_status.setWordWrap(True)
        lay.addWidget(self.lbl_imp_status)

        lay.addStretch(1)

        actions = QHBoxLayout()
        self.btn_imp_start = QPushButton("بدء الإضافة والفهرسة")
        self.btn_imp_pause = QPushButton("إيقاف مؤقت (حفظ نقطة الاستئناف)")
        self.btn_imp_pause.setEnabled(False)
        self.btn_imp_review = QPushButton("مراجعة التصحيحات")
        self.btn_imp_review.setEnabled(False)
        self.btn_imp_open = QPushButton("فتح الكتاب في الشاملة")
        self.btn_imp_open.setEnabled(False)

        self.btn_imp_start.clicked.connect(self._start_import)
        self.btn_imp_pause.clicked.connect(self._request_pause)
        self.btn_imp_review.clicked.connect(lambda: self._open_review(self._last_import_uid))
        self.btn_imp_open.clicked.connect(self._open_imported_book)

        actions.addWidget(self.btn_imp_start)
        actions.addWidget(self.btn_imp_pause)
        actions.addWidget(self.btn_imp_review)
        actions.addWidget(self.btn_imp_open)
        actions.addStretch(1)
        lay.addLayout(actions)

        self._update_import_fields()

    def _build_batch_folder_tab(self, page):
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(7)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        grid.addWidget(QLabel("مجلد الكتب (PDF):"), 0, 0)
        self.ed_batch_dir = QLineEdit()
        self.ed_batch_dir.setReadOnly(True)
        self.ed_batch_dir.setPlaceholderText("اختر مجلداً يحتوي على عدة كتب بصيغة PDF لتحويلها وفهرستها في الشاملة...")
        self.btn_batch_pick_dir = QPushButton("اختيار مجلد...")
        self.btn_batch_pick_dir.clicked.connect(self._pick_batch_folder)
        self.btn_batch_rescan = QPushButton("إعادة الفحص")
        self.btn_batch_rescan.setEnabled(False)
        self.btn_batch_rescan.clicked.connect(self._rescan_current_batch_folder)
        grid.addWidget(self.ed_batch_dir, 0, 1, 1, 3)
        dir_btns = QHBoxLayout()
        dir_btns.setSpacing(5)
        dir_btns.addWidget(self.btn_batch_pick_dir)
        dir_btns.addWidget(self.btn_batch_rescan)
        grid.addLayout(dir_btns, 0, 4)

        opts_row = QHBoxLayout()
        opts_row.setSpacing(14)
        self.chk_batch_subfolders = QCheckBox("تضمين المجلدات الفرعية")
        self.chk_batch_subfolders.setChecked(True)
        self.chk_batch_subfolders.toggled.connect(self._on_batch_scan_option_changed)
        self.chk_batch_subfolder_author = QCheckBox("استنتاج اسم المؤلف من اسم المجلد الفرعي (إن لم يُحدّد مؤلف عام)")
        self.chk_batch_subfolder_author.setChecked(False)
        self.chk_batch_subfolder_author.toggled.connect(self._on_batch_subfolder_author_toggled)
        opts_row.addWidget(self.chk_batch_subfolders)
        opts_row.addWidget(self.chk_batch_subfolder_author)
        opts_row.addStretch(1)
        grid.addLayout(opts_row, 1, 1, 1, 4)

        grid.addWidget(QLabel("دقة التحويل:"), 2, 0)
        self.cmb_batch_ocr_mode = QComboBox()
        self._populate_ocr_mode_combo(self.cmb_batch_ocr_mode)
        grid.addWidget(self.cmb_batch_ocr_mode, 2, 1, 1, 4)

        self.chk_batch_skip_ms = QCheckBox(
            "تجاوز صفحات صور المخطوطات التوثيقية تلقائياً"
        )
        self.chk_batch_skip_ms.setChecked(self._skip_ms_default)
        self.chk_batch_skip_ms.toggled.connect(self._on_skip_ms_toggled)
        grid.addWidget(self.chk_batch_skip_ms, 3, 1, 1, 4)

        grid.addWidget(QLabel("التصنيف الموحد:"), 4, 0)
        self.cmb_batch_cat = QComboBox()
        for cid, cname in shamela_sync.get_categories():
            self.cmb_batch_cat.addItem(cname, cid)
        idx_def_cat = self.cmb_batch_cat.findData(39)
        if idx_def_cat >= 0:
            self.cmb_batch_cat.setCurrentIndex(idx_def_cat)
        grid.addWidget(self.cmb_batch_cat, 4, 1, 1, 2)

        grid.addWidget(QLabel("المؤلف العام:"), 4, 3)
        self.ed_batch_author = QLineEdit()
        self.ed_batch_author.setPlaceholderText("اختياري (يمكن تعديل كل كتاب من الجدول)")
        grid.addWidget(self.ed_batch_author, 4, 4)

        lay.addLayout(grid)

        # Toolbar above the books queue table
        tbl_bar = QHBoxLayout()
        self.lbl_batch_summary = QLabel("قائمة كتب المجلد: لم يتم اختيار مجلد بعد (يمكنك تعديل اسم الكتاب أو الجزء/الطبعة أو المؤلف مباشرة في الجدول).")
        self.lbl_batch_summary.setWordWrap(True)
        self.btn_batch_select_all = QPushButton("تحديد الكل")
        self.btn_batch_select_all.setEnabled(False)
        self.btn_batch_select_all.clicked.connect(lambda: self._set_all_batch_checks(True))
        self.btn_batch_clear_sel = QPushButton("إلغاء التحديد")
        self.btn_batch_clear_sel.setEnabled(False)
        self.btn_batch_clear_sel.clicked.connect(lambda: self._set_all_batch_checks(False))
        tbl_bar.addWidget(self.lbl_batch_summary, 1)
        tbl_bar.addWidget(self.btn_batch_select_all)
        tbl_bar.addWidget(self.btn_batch_clear_sel)
        lay.addLayout(tbl_bar)

        self.tbl_batch = QTableWidget(0, 6, self)
        self.tbl_batch.setLayoutDirection(Qt.RightToLeft)
        self.tbl_batch.setHorizontalHeaderLabels([
            "تضمين",
            "اسم الكتاب (قابل للتعديل)",
            "الطبعة / الجزء",
            "المؤلف (اختياري)",
            "الصفحات",
            "الحالة والتقدم",
        ])
        self.tbl_batch.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_batch.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_batch.itemSelectionChanged.connect(self._update_batch_selected_book_actions)
        self.tbl_batch.itemChanged.connect(self._on_batch_table_item_changed)
        bhdr = self.tbl_batch.horizontalHeader()
        bhdr.setSectionResizeMode(self._COL_CHECK, QHeaderView.ResizeToContents)
        bhdr.setSectionResizeMode(self._COL_TITLE, QHeaderView.Stretch)
        bhdr.setSectionResizeMode(self._COL_EDITION, QHeaderView.ResizeToContents)
        bhdr.setSectionResizeMode(self._COL_AUTHOR, QHeaderView.ResizeToContents)
        bhdr.setSectionResizeMode(self._COL_PAGES, QHeaderView.ResizeToContents)
        bhdr.setSectionResizeMode(self._COL_STATUS, QHeaderView.Stretch)
        lay.addWidget(self.tbl_batch, 1)

        prog_grid = QGridLayout()
        prog_grid.setHorizontalSpacing(8)
        prog_grid.setVerticalSpacing(4)
        prog_grid.addWidget(QLabel("الكتاب الحالي:"), 0, 0)
        self.prog_batch_book = QProgressBar()
        self.prog_batch_book.setRange(0, 100)
        self.prog_batch_book.setValue(0)
        prog_grid.addWidget(self.prog_batch_book, 0, 1)

        prog_grid.addWidget(QLabel("إجمالي المجلد:"), 1, 0)
        self.prog_batch_total = QProgressBar()
        self.prog_batch_total.setRange(0, 100)
        self.prog_batch_total.setValue(0)
        prog_grid.addWidget(self.prog_batch_total, 1, 1)
        lay.addLayout(prog_grid)

        self.lbl_batch_status = QLabel(
            "جاهز: اختر مجلداً يحوي كتب PDF ليتم فحصها وتحويلها وفهرستها تباعاً بتسريع GPU الدافئ دون إعادة تشغيل النموذج بين الكتب."
        )
        self.lbl_batch_status.setWordWrap(True)
        lay.addWidget(self.lbl_batch_status)

        actions = QHBoxLayout()
        self.btn_batch_start = QPushButton("بدء تحويل وإضافة الكتب المحددة")
        self.btn_batch_start.setEnabled(False)
        self.btn_batch_pause = QPushButton("إيقاف مؤقت آمن (حفظ نقاط الاستئناف)")
        self.btn_batch_pause.setEnabled(False)
        self.btn_batch_review_sel = QPushButton("مراجعة تصحيحات الكتاب المحدد")
        self.btn_batch_review_sel.setEnabled(False)
        self.btn_batch_open_sel = QPushButton("فتح الكتاب المحدد في الشاملة")
        self.btn_batch_open_sel.setEnabled(False)

        self.btn_batch_start.clicked.connect(self._start_batch_folder_import)
        self.btn_batch_pause.clicked.connect(self._request_pause)
        self.btn_batch_review_sel.clicked.connect(self._review_selected_batch_book)
        self.btn_batch_open_sel.clicked.connect(self._open_selected_batch_book)

        actions.addWidget(self.btn_batch_start)
        actions.addWidget(self.btn_batch_pause)
        actions.addWidget(self.btn_batch_review_sel)
        actions.addWidget(self.btn_batch_open_sel)
        actions.addStretch(1)
        lay.addLayout(actions)

    def _build_convert_tab(self, page):
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)

        grid.addWidget(QLabel("ملف PDF المصدر:"), 0, 0)
        self.ed_conv_pdf = QLineEdit()
        self.ed_conv_pdf.setReadOnly(True)
        self.btn_conv_pdf = QPushButton("اختيار...")
        self.btn_conv_pdf.clicked.connect(self._pick_conv_pdf)
        grid.addWidget(self.ed_conv_pdf, 0, 1)
        grid.addWidget(self.btn_conv_pdf, 0, 2)

        grid.addWidget(QLabel("ملف TXT الناتج:"), 1, 0)
        self.ed_conv_txt = QLineEdit()
        self.btn_conv_txt = QPushButton("حفظ باسم...")
        self.btn_conv_txt.clicked.connect(self._pick_conv_out_txt)
        grid.addWidget(self.ed_conv_txt, 1, 1)
        grid.addWidget(self.btn_conv_txt, 1, 2)

        grid.addWidget(QLabel("دقة التحويل:"), 2, 0)
        self.cmb_conv_ocr_mode = QComboBox()
        self._populate_ocr_mode_combo(self.cmb_conv_ocr_mode)
        self.cmb_conv_ocr_mode.blockSignals(True)
        self.cmb_conv_ocr_mode.setCurrentIndex(self.cmb_conv_ocr_mode.findData("cpu_fast"))
        self.cmb_conv_ocr_mode.blockSignals(False)
        grid.addWidget(self.cmb_conv_ocr_mode, 2, 1, 1, 2)

        self.chk_conv_skip_ms = QCheckBox(
            "تجاوز صفحات صور المخطوطات التوثيقية تلقائياً"
        )
        self.chk_conv_skip_ms.setChecked(self._skip_ms_default)
        self.chk_conv_skip_ms.toggled.connect(self._on_skip_ms_toggled)
        grid.addWidget(self.chk_conv_skip_ms, 3, 1, 1, 2)

        lay.addLayout(grid)

        self.prog_conv = QProgressBar()
        self.prog_conv.setRange(0, 100)
        self.prog_conv.setValue(0)
        lay.addWidget(self.prog_conv)

        self.lbl_conv_status = QLabel(
            "يُستخرج النص الرقمي مباشرةً وتُقرأ الصفحات المصوّرة وفق وضع التحويل المحدد. يمكنك إيقاف التحويل واستئنافه من آخر صفحة محفوظة."
        )
        self.lbl_conv_status.setWordWrap(True)
        lay.addWidget(self.lbl_conv_status)

        lay.addStretch(1)

        actions = QHBoxLayout()
        self.btn_conv_start = QPushButton("بدء التحويل (أو الاستئناف)")
        self.btn_conv_pause = QPushButton("إيقاف مؤقت")
        self.btn_conv_pause.setEnabled(False)
        self.btn_conv_review = QPushButton("مراجعة التصحيحات")
        self.btn_conv_review.setEnabled(False)

        self.btn_conv_start.clicked.connect(self._start_convert_only)
        self.btn_conv_pause.clicked.connect(self._request_pause)
        self.btn_conv_review.clicked.connect(self._review_converted_txt)

        actions.addWidget(self.btn_conv_start)
        actions.addWidget(self.btn_conv_pause)
        actions.addWidget(self.btn_conv_review)
        actions.addStretch(1)
        lay.addLayout(actions)

    def _active_selected_mode(self):
        idx = self.tabs.currentIndex()
        if idx == 1:
            return str(self.cmb_batch_ocr_mode.currentData() or "smart_hybrid")
        if idx == 2:
            return str(self.cmb_conv_ocr_mode.currentData() or "cpu_fast")
        return str(self.cmb_imp_ocr_mode.currentData() or "smart_hybrid")

    def _refresh_hw_banner(self, *_args):
        mode = self._active_selected_mode()
        ms_badge = " • حارس تخطي صور المخطوطات: نشط" if self._skip_ms_default else " • تخطي صور المخطوطات: معطل"
        if not self._hw_info:
            if mode == "cpu_fast":
                self.lbl_hw_banner.setText(
                    "حالة محرك التحويل: وضع CPU متعدد الأنوية السريع (Qalam الرقمي + Waraqa ONNX)" + ms_badge
                )
            return

        hw = self._hw_info.get("hardware") or {}
        engines = self._hw_info.get("engines") or {}
        prof = self._hw_info.get("selected_vlm_profile") or {}
        n_slots = int(prof.get("n_slots") or hw.get("n_slots") or 1)
        slots_txt = "قناتان متوازيتان 2× Slots + FlashAttn" if n_slots >= 2 else "FlashAttn Turbo"

        if not self._hw_info.get("ok", True):
            txt = "تعذر التحقق من جاهزية محركات التحويل — " + str(self._hw_info.get("error") or engines.get("errors"))
        elif mode == "cpu_fast":
            txt = "حالة محرك التحويل: CPU فقط (Qalam + Waraqa / Tesseract)" + ms_badge
        elif hw.get("accelerator") == "GPU_VULKAN":
            txt = "التسريع المتوقع للتحويل عبر Vulkan ({} • {}) • النموذج: {}{}".format(
                hw.get("device_name") or prof.get("device") or "Vulkan0",
                slots_txt,
                prof.get("model_name") or "Nuqta-Arabic-OCR-4B",
                ms_badge,
            )
        elif hw.get("vlm_available"):
            txt = "حالة محرك التحويل: وضع المعالج CPU ({}) • Qalam + Waraqa جاهزة محلياً{}".format(
                prof.get("model_name") or "Nuqta-OCR",
                ms_badge,
            )
        else:
            txt = "حالة محرك التحويل: مسار CPU المحلي (Qalam + Waraqa ONNX)" + ms_badge
        self.lbl_hw_banner.setText(txt)

    def _probe_hardware_async(self):
        py_exe = _ext_python_exe()
        if not os.path.isfile(py_exe):
            self.lbl_hw_banner.setText("حالة محرك التحويل: بيئة ext_runtime غير متوفرة")
            return

        sig = _HardwareProbeSignals(self)

        def on_probed(payload):
            self._hw_info = payload
            self._refresh_hw_banner()

        sig.probed.connect(on_probed)
        self._hw_probe_sig = sig

        def _probe():
            try:
                cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.Popen(
                    [py_exe, "-B", "-X", "utf8", "-m", "shamela_ocr_worker", "--command", "self-check", "--quick"],
                    env=_clean_subproc_env(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    universal_newlines=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=cflags,
                )
                try:
                    out, _ = proc.communicate(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate()
                    raise
                for ln in (out or "").splitlines():
                    ln = ln.strip()
                    if ln.startswith("{"):
                        data = json.loads(ln)
                        if data.get("event") == "self_check":
                            sig.probed.emit(data)
                            return
                raise RuntimeError("لم تصل نتيجة فحص المحركات")
            except Exception as exc:
                sig.probed.emit({"ok": False, "error": str(exc)})

        t = threading.Thread(target=_probe, name="shamela-ext-hw-probe", daemon=True)
        t.start()

    # ------------------------------------------------------------------
    # Batch Folder PDF Discovery, Validation, Deduplication & Execution
    # ------------------------------------------------------------------

    def _pick_batch_folder(self):
        if self._running or self._scanning_folder:
            return
        start_dir = self.ed_batch_dir.text().strip() or ""
        folder = QFileDialog.getExistingDirectory(self, "اختيار مجلد كتب PDF", start_dir)
        if folder:
            self.ed_batch_dir.setText(folder)
            self._scan_batch_folder_async(folder)

    def _rescan_current_batch_folder(self):
        if self._running or self._scanning_folder:
            return
        folder = self.ed_batch_dir.text().strip()
        if folder and os.path.isdir(folder):
            self._scan_batch_folder_async(folder)

    def _on_batch_scan_option_changed(self, _checked):
        if self._running or self._scanning_folder:
            return
        folder = self.ed_batch_dir.text().strip()
        if folder and os.path.isdir(folder):
            self._scan_batch_folder_async(folder)

    def _on_batch_subfolder_author_toggled(self, checked):
        if self._running or self._scanning_folder or not self._batch_entries:
            return
        folder = self.ed_batch_dir.text().strip()
        self.tbl_batch.blockSignals(True)
        try:
            for r, entry in enumerate(self._batch_entries):
                _, _, sub_auth = _parse_filename_metadata(
                    entry["pdf_path"], folder_root=folder, infer_author_from_subfolder=bool(checked)
                )
                it = self.tbl_batch.item(r, self._COL_AUTHOR)
                if it is not None:
                    cur = (it.text() or "").strip()
                    if checked and not cur and sub_auth:
                        it.setText(sub_auth)
                        entry["author_name"] = sub_auth
                    elif not checked and cur == entry.get("inferred_sub_author", ""):
                        it.setText("")
                        entry["author_name"] = ""
                    entry["inferred_sub_author"] = sub_auth
        finally:
            self.tbl_batch.blockSignals(False)

    def _scan_batch_folder_async(self, folder_path):
        self._scanning_folder = True
        self._batch_entries = []
        self.tbl_batch.setRowCount(0)
        self.prog_batch_book.setValue(0)
        self.prog_batch_total.setValue(0)
        self.btn_batch_review_sel.setEnabled(False)
        self.btn_batch_open_sel.setEnabled(False)
        self._set_busy_controls_locked(self._running)
        self.lbl_batch_status.setText("جاري فحص المجلد والتحقق من سلامة ملفات PDF وبصماتها...")

        inc_sub = bool(self.chk_batch_subfolders.isChecked())
        infer_auth = bool(self.chk_batch_subfolder_author.isChecked())
        home_dir = shamela_sync.get_shamela_home()

        sig = _FolderScanSignals(self)

        def on_scan_prog(cur, tot, fn):
            if tot > 0:
                self.prog_batch_total.setValue(int(cur * 100 / tot))
            self.lbl_batch_status.setText("جاري فحص الملف {} من {}: {}".format(cur, tot, fn))

        def on_scan_done(entries):
            self._scanning_folder = False
            self.prog_batch_total.setValue(0)
            self._populate_batch_table(entries)
            self._set_busy_controls_locked(self._running)

        def on_scan_failed(message):
            self._scanning_folder = False
            self._set_busy_controls_locked(self._running)
            self.lbl_batch_status.setText("تعذر فحص المجلد " + message)

        sig.failed.connect(on_scan_failed)
        sig.progress.connect(on_scan_prog)
        sig.finished.connect(on_scan_done)
        self._folder_scan_sig = sig

        def _scanner():
            try:
                _collect_files()
            except Exception as exc:
                sig.failed.emit(str(exc))

        def _collect_files():
            paths = _scan_folder_pdfs(folder_path, include_subfolders=inc_sub)
            bg_store = shamela_sync.get_layers_store(home_dir)
            existing_books = bg_store.list_custom_books(include_conversion_only=False)
            by_sha = {}
            for b in existing_books:
                s = b.get("pdf_sha256")
                if s:
                    by_sha.setdefault(s, []).append(b)

            seen_folder_sha = {}
            results = []
            tot = len(paths)
            for idx, p in enumerate(paths, 1):
                sig.progress.emit(idx, tot, os.path.basename(p))
                title, edition, sub_author = _parse_filename_metadata(
                    p, folder_root=folder_path, infer_author_from_subfolder=infer_auth
                )
                ok, page_cnt, err_ar = _inspect_pdf_file(p)
                entry = {
                    "pdf_path": p,
                    "rel_path": os.path.relpath(p, folder_path),
                    "title": title,
                    "edition_label": edition,
                    "author_name": sub_author,
                    "inferred_sub_author": sub_author,
                    "valid": ok,
                    "page_count": page_cnt,
                    "pdf_sha256": None,
                    "state": "ready",
                    "status_text": "جاهز للتحويل والإضافة",
                    "checked": ok,
                    "book_uid": None,
                    "shamela_book_id": None,
                    "done_pages": 0,
                }
                if not ok:
                    entry["state"] = "invalid"
                    entry["status_text"] = "غير صالح: " + err_ar
                    entry["checked"] = False
                    results.append(entry)
                    continue

                try:
                    sha = shamela_sync.sha256_file(p)
                except Exception as exc:
                    entry["valid"] = False
                    entry["state"] = "invalid"
                    entry["status_text"] = "تعذرت قراءة الملف: " + str(exc)[:50]
                    entry["checked"] = False
                    results.append(entry)
                    continue

                entry["pdf_sha256"] = sha
                if sha in seen_folder_sha:
                    entry["state"] = "dup_in_folder"
                    entry["checked"] = False
                    entry["status_text"] = "نسخة مكررة داخل المجلد (مطابقة لـ «{}»)".format(seen_folder_sha[sha])
                    results.append(entry)
                    continue
                seen_folder_sha[sha] = os.path.basename(p)

                matches = by_sha.get(sha) or []
                indexed_match = None
                resumable_match = None
                for m in matches:
                    if m.get("sync_state") == "indexed" and m.get("shamela_book_id"):
                        indexed_match = m
                        break
                    if m.get("source_type") == "pdf" and m.get("sync_state") in ("pending", "converting", "paused", "ready_unindexed", "failed"):
                        resumable_match = m

                if indexed_match is not None:
                    bid = indexed_match.get("shamela_book_id")
                    entry["state"] = "already_indexed"
                    entry["checked"] = False
                    entry["book_uid"] = indexed_match.get("book_uid")
                    entry["shamela_book_id"] = int(bid) if bid else None
                    entry["done_pages"] = page_cnt
                    entry["status_text"] = "مضاف مسبقاً في المكتبة (رقم: {}) — تم تخطيه".format(bid)
                elif resumable_match is not None:
                    buid = resumable_match["book_uid"]
                    done_cnt = len(bg_store.get_completed_raw_pages(buid))
                    entry["book_uid"] = buid
                    entry["done_pages"] = done_cnt
                    if resumable_match.get("book_title"):
                        entry["title"] = resumable_match["book_title"]
                    if resumable_match.get("edition_label"):
                        entry["edition_label"] = resumable_match["edition_label"]
                    if resumable_match.get("author_name"):
                        entry["author_name"] = resumable_match["author_name"]
                    if done_cnt >= page_cnt and page_cnt > 0:
                        entry["state"] = "ready_unindexed"
                        entry["status_text"] = "مستخرج بالكامل ({} ص) — جاهز للفهرسة الفورية".format(page_cnt)
                    elif done_cnt > 0:
                        entry["state"] = "resumable"
                        entry["status_text"] = "استئناف تلقائي من صفحة {} من {}".format(done_cnt + 1, page_cnt)
                    else:
                        entry["state"] = "ready"
                        entry["status_text"] = "جاهز للتحويل والإضافة"

                results.append(entry)
            sig.finished.emit(results)

        threading.Thread(target=_scanner, name="shamela-ext-folder-scan", daemon=True).start()

    def _populate_batch_table(self, entries):
        self._batch_entries = list(entries)
        self.tbl_batch.blockSignals(True)
        try:
            self.tbl_batch.setRowCount(len(self._batch_entries))
            for r, e in enumerate(self._batch_entries):
                # Column 0: Checkbox + row number
                chk_it = QTableWidgetItem(str(r + 1))
                chk_it.setTextAlignment(Qt.AlignCenter)
                if e["valid"]:
                    chk_it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    chk_it.setCheckState(Qt.Checked if e["checked"] else Qt.Unchecked)
                else:
                    chk_it.setFlags(Qt.ItemIsSelectable)
                    chk_it.setCheckState(Qt.Unchecked)
                chk_it.setToolTip(e["rel_path"])
                self.tbl_batch.setItem(r, self._COL_CHECK, chk_it)

                # Column 1: Editable Book Title
                t_it = QTableWidgetItem(e["title"])
                t_it.setToolTip("الملف: {}\nانقر مرتين لتعديل اسم الكتاب".format(e["rel_path"]))
                if e["valid"]:
                    t_it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable)
                else:
                    t_it.setFlags(Qt.ItemIsSelectable)
                self.tbl_batch.setItem(r, self._COL_TITLE, t_it)

                # Column 2: Editable Edition / Part
                ed_it = QTableWidgetItem(e["edition_label"])
                ed_it.setToolTip("الطبعة أو رقم الجزء/المجلد (قابل للتعديل)")
                if e["valid"]:
                    ed_it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable)
                else:
                    ed_it.setFlags(Qt.ItemIsSelectable)
                self.tbl_batch.setItem(r, self._COL_EDITION, ed_it)

                # Column 3: Editable Author
                au_it = QTableWidgetItem(e["author_name"])
                au_it.setToolTip("اسم المؤلف الخاص بهذا الكتاب (يُقدم على المؤلف العام إن وُجد)")
                if e["valid"]:
                    au_it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable)
                else:
                    au_it.setFlags(Qt.ItemIsSelectable)
                self.tbl_batch.setItem(r, self._COL_AUTHOR, au_it)

                # Column 4: Pages count (Read-only)
                pg_it = QTableWidgetItem(str(e["page_count"]) if e["page_count"] > 0 else "—")
                pg_it.setTextAlignment(Qt.AlignCenter)
                pg_it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.tbl_batch.setItem(r, self._COL_PAGES, pg_it)

                # Column 5: Status & Progress (Read-only)
                st_it = QTableWidgetItem(e["status_text"])
                st_it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                st_it.setToolTip(e["status_text"])
                self.tbl_batch.setItem(r, self._COL_STATUS, st_it)
        finally:
            self.tbl_batch.blockSignals(False)

        self._refresh_batch_selection_summary()
        if not self._batch_entries:
            self.lbl_batch_status.setText("لم يتم العثور على أي ملفات PDF داخل المجلد المحدد.")
        else:
            self.lbl_batch_status.setText(
                "اكتمل فحص المجلد: راجع القائمة أو عدّل أي عنوان عند الحاجة، ثم اضغط «بدء تحويل وإضافة الكتب المحددة»."
            )

    def _on_batch_table_item_changed(self, item):
        if item is None:
            return
        r = item.row()
        c = item.column()
        if not (0 <= r < len(self._batch_entries)):
            return
        entry = self._batch_entries[r]
        if c == self._COL_CHECK:
            entry["checked"] = (item.checkState() == Qt.Checked)
            self._refresh_batch_selection_summary()
        elif c == self._COL_TITLE:
            val = (item.text() or "").strip()
            if val:
                entry["title"] = val
            else:
                self.tbl_batch.blockSignals(True)
                item.setText(entry["title"])
                self.tbl_batch.blockSignals(False)
        elif c == self._COL_EDITION:
            entry["edition_label"] = (item.text() or "").strip()
        elif c == self._COL_AUTHOR:
            entry["author_name"] = (item.text() or "").strip()

    def _set_all_batch_checks(self, checked):
        if self._running or not self._batch_entries:
            return
        self.tbl_batch.blockSignals(True)
        try:
            for r, e in enumerate(self._batch_entries):
                if not e["valid"]:
                    continue
                if checked and e["state"] in ("already_indexed", "dup_in_folder"):
                    # Keep already-indexed and exact-duplicate files unchecked unless manually checked
                    continue
                e["checked"] = bool(checked)
                it = self.tbl_batch.item(r, self._COL_CHECK)
                if it is not None:
                    it.setCheckState(Qt.Checked if e["checked"] else Qt.Unchecked)
        finally:
            self.tbl_batch.blockSignals(False)
        self._refresh_batch_selection_summary()

    def _refresh_batch_selection_summary(self):
        total = len(self._batch_entries)
        selected = [e for e in self._batch_entries if e["valid"] and e["checked"]]
        sel_pages = sum(int(e["page_count"] or 0) for e in selected)
        already = sum(1 for e in self._batch_entries if e["state"] == "already_indexed")
        invalid = sum(1 for e in self._batch_entries if not e["valid"])
        self.lbl_batch_summary.setText(
            "إجمالي ملفات PDF: {} | المحدد للإضافة الآن: {} كتاب ({} صفحة) | مضاف مسبقاً: {} | تالف/محمي: {}".format(
                total, len(selected), sel_pages, already, invalid
            )
        )
        if not self._running and not self._scanning_folder:
            self.btn_batch_start.setEnabled(len(selected) > 0)

    def _set_batch_row_status(self, row, text):
        if 0 <= row < len(self._batch_entries):
            self._batch_entries[row]["status_text"] = text
            it = self.tbl_batch.item(row, self._COL_STATUS)
            if it is not None:
                it.setText(text)
                it.setToolTip(text)

    def _selected_batch_row(self):
        sel = self.tbl_batch.selectionModel()
        if sel is None:
            return -1
        rows = sel.selectedRows()
        return rows[0].row() if rows else -1

    def _update_batch_selected_book_actions(self):
        r = self._selected_batch_row()
        if self._running or not (0 <= r < len(self._batch_entries)):
            self.btn_batch_review_sel.setEnabled(False)
            self.btn_batch_open_sel.setEnabled(False)
            return
        e = self._batch_entries[r]
        self.btn_batch_review_sel.setEnabled(bool(e.get("book_uid")))
        self.btn_batch_open_sel.setEnabled(bool(e.get("shamela_book_id")))

    def _review_selected_batch_book(self):
        r = self._selected_batch_row()
        if not (0 <= r < len(self._batch_entries)):
            return
        buid = self._batch_entries[r].get("book_uid")
        if buid:
            self._open_review(buid)

    def _open_selected_batch_book(self):
        r = self._selected_batch_row()
        if not (0 <= r < len(self._batch_entries)) or not self.main_window:
            return
        bid = self._batch_entries[r].get("shamela_book_id")
        if not bid:
            return
        try:
            self.main_window.showBook(int(bid), 1)
        except Exception:
            try:
                self.main_window.showBook(int(bid))
            except Exception:
                pass

    def _update_overall_batch_progress(self):
        if self._batch_total_target_pages <= 0:
            return
        done_sum = sum(int(self._batch_row_done_pages.get(r, 0)) for r in self._batch_target_rows)
        pct = min(100, max(0, int(done_sum * 100 / self._batch_total_target_pages)))
        self.prog_batch_total.setValue(pct)

    def _finalize_and_index_batch_book(self, row, vlm_cnt=0, ms_cnt=0):
        """Index one OCR-completed book into Shamela DB & Lucene immediately and atomically."""
        entry = self._batch_entries[row]
        book_uid = entry["book_uid"]
        self._set_batch_row_status(row, "جاري الفهرسة الذرية في قواعد وبحث الشاملة...")
        self.tbl_batch.viewport().update()

        pages_txt = self.store.iter_rendered_text(book_uid)
        toc = txt_ingestor.extract_toc_from_pages(pages_txt)
        if toc:
            self.store.save_toc_entries(book_uid, toc)

        need_snapshot = not self._batch_snapshot_done
        book_id = shamela_sync.sync_book_to_shamela(
            book_uid,
            progress_cb=None,
            snapshot_master=need_snapshot,
            refresh_ui=True,
        )
        self._batch_snapshot_done = True
        entry["shamela_book_id"] = book_id
        entry["state"] = "already_indexed"
        entry["checked"] = False
        self._batch_row_done_pages[row] = int(entry["page_count"] or 0)
        self._batch_indexed_count += 1

        self.tbl_batch.blockSignals(True)
        chk_it = self.tbl_batch.item(row, self._COL_CHECK)
        if chk_it is not None:
            chk_it.setCheckState(Qt.Unchecked)
        self.tbl_batch.blockSignals(False)

        extra = []
        if vlm_cnt > 0:
            extra.append("Nuqta: {}".format(vlm_cnt))
        if ms_cnt > 0:
            extra.append("مخطوطات متخطاة: {}".format(ms_cnt))
        extra_str = (" • " + " | ".join(extra)) if extra else ""
        self._set_batch_row_status(row, "تمت الإضافة والفهرسة بنجاح (رقم الكتاب: {}{})".format(book_id, extra_str))
        self._last_import_uid = book_uid
        self._last_import_book_id = book_id
        self._update_overall_batch_progress()

    def _start_batch_folder_import(self):
        if self._running or self._scanning_folder:
            return
        target_rows = [r for r, e in enumerate(self._batch_entries) if e["valid"] and e["checked"]]
        if not target_rows:
            customs.customMessage("تنبيه", "يرجى تحديد كتاب واحد على الأقل من جدول المجلد للبدء.")
            return

        py_exe = _ext_python_exe()
        if not os.path.isfile(py_exe):
            customs.customMessage("خطأ", "بيئة التشغيل المعزولة لـ OCR غير موجودة: " + py_exe)
            return

        cat_id = int(self.cmb_batch_cat.currentData() or 39)
        global_author = self.ed_batch_author.text().strip()
        selected_mode = str(self.cmb_batch_ocr_mode.currentData() or "smart_hybrid")
        skip_ms = bool(self.chk_batch_skip_ms.isChecked())

        self._running = True
        self._set_busy_controls_locked(True)
        self.tbl_batch.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.btn_batch_pause.setEnabled(True)
        self.btn_batch_review_sel.setEnabled(False)
        self.btn_batch_open_sel.setEnabled(False)

        self._batch_target_rows = list(target_rows)
        self._batch_row_done_pages = {r: int(self._batch_entries[r].get("done_pages") or 0) for r in target_rows}
        self._batch_total_target_pages = max(1, sum(int(self._batch_entries[r]["page_count"] or 1) for r in target_rows))
        self._batch_job_to_row = {}
        self._batch_indexed_count = 0
        self._batch_failed_count = 0
        self._batch_snapshot_done = False
        self.prog_batch_book.setValue(0)
        self._update_overall_batch_progress()

        self._stop_file = os.path.join(self.store.vault_dir, "batch_pause.flag")
        if os.path.exists(self._stop_file):
            try:
                os.remove(self._stop_file)
            except OSError as exc:
                self.lbl_batch_status.setText("تعذر الاستئناف " + str(exc))
                self._finish_batch_ui_state(preserve_status=True)
                return

        # Step 1: Register / resume Layer 1 sources and index any already-extracted (`ready_unindexed`) books
        all_custom = self.store.list_custom_books(include_conversion_only=False)
        resumable = {}
        for b in all_custom:
            if b.get("source_type") == "pdf" and b.get("sync_state") in ("pending", "converting", "paused", "ready_unindexed", "failed"):
                resumable.setdefault((b.get("pdf_sha256"), b.get("edition_label") or ""), b)
        ocr_job_ids = []

        for r in target_rows:
            entry = self._batch_entries[r]
            title = (entry["title"] or "").strip() or "كتاب مضاف"
            edition_label = (entry["edition_label"] or "").strip()
            author_name = (entry["author_name"] or "").strip() or global_author
            pdf_path = entry["pdf_path"]
            sha = entry.get("pdf_sha256") or shamela_sync.sha256_file(pdf_path)

            resumed_src = resumable.get((sha, edition_label))
            try:
                if resumed_src is not None:
                    src = resumed_src
                else:
                    # Auto-disambiguate edition label if same SHA was already indexed under the same empty edition
                    eff_edition = edition_label
                    if self.store.find_duplicate_book(pdf_sha256=sha, edition_label=eff_edition) is not None:
                        eff_edition = (eff_edition + " - نسخة إضافية").strip(" -")
                        entry["edition_label"] = eff_edition
                    src, _ = self.store.register_layer1_source(
                        book_title=title,
                        source_type="pdf",
                        category_id=cat_id,
                        author_name=author_name,
                        edition_label=eff_edition,
                        pdf_path=pdf_path,
                    )
                    resumable[(sha, eff_edition)] = src
            except Exception as exc:
                self._batch_failed_count += 1
                self._set_batch_row_status(r, "تخطي: " + str(exc))
                continue

            book_uid = src["book_uid"]
            entry["book_uid"] = book_uid

            # Update user-edited title / author / category in layer1_sources if resumed
            if resumed_src is not None:
                try:
                    con = self.store._connect(readonly=False)
                    try:
                        con.execute(
                            "UPDATE layer1_sources SET book_title = ?, author_name = ?, category_id = ?, edition_label = ? WHERE book_uid = ?",
                            (title, author_name or None, cat_id, entry["edition_label"], book_uid),
                        )
                        con.commit()
                    finally:
                        con.close()
                except Exception:
                    pass

            done_cnt = len(self.store.get_completed_raw_pages(book_uid))
            self._batch_row_done_pages[r] = done_cnt
            if done_cnt >= int(entry["page_count"] or 0) and int(entry["page_count"] or 0) > 0:
                try:
                    self.store.rebuild_layer4_book(book_uid, missing_only=True)
                    self._finalize_and_index_batch_book(r)
                except Exception as exc:
                    self._batch_failed_count += 1
                    self._set_batch_row_status(r, "فشلت الفهرسة: " + str(exc))
                continue

            try:
                job = self.store.create_or_resume_job(
                    book_uid,
                    job_kind="import_book",
                    ocr_mode=selected_mode,
                    job_options={"skip_manuscripts": skip_ms, "release": "1.4"},
                )
                jid = int(job["job_id"])
                if jid in self._batch_job_to_row:
                    self._set_batch_row_status(r, "نفس الملف والطبعة قيد التحويل بالفعل")
                    continue
                self._batch_job_to_row[jid] = r
                ocr_job_ids.append(jid)
                self._set_batch_row_status(r, "في قائمة الانتظار للتحويل الدفعي...")
            except Exception as exc:
                self._batch_failed_count += 1
                self._set_batch_row_status(r, "تعذر إنشاء المهمة: " + str(exc))

        if not ocr_job_ids:
            self._finish_batch_ui_state(paused=False)
            return

        # Step 2: Run all pending OCR jobs inside a SINGLE warm `run-batch-jobs` worker process
        db_path = shamela_sync.get_ext_db_path()
        skip_flag = "1" if skip_ms else "0"
        jobs_csv = ",".join(str(j) for j in ocr_job_ids)
        stop_file = self._stop_file

        bsig = _BatchWorkerSignals(self)
        bsig.job_event.connect(self._on_batch_worker_event)
        bsig.worker_exited.connect(self._on_batch_worker_exited)
        self._batch_sig = bsig

        def _batch_proc_runner():
            err_tail = ""
            rc = 1
            try:
                cmd = [
                    py_exe, "-B", "-X", "utf8", "-m", "shamela_ocr_worker",
                    "--command", "run-batch-jobs",
                    "--db", db_path,
                    "--job-ids", jobs_csv,
                    "--stop-file", stop_file,
                    "--skip-manuscripts", skip_flag,
                ]
                for evt in _run_worker_events(cmd, stop_file):
                    bsig.job_event.emit(evt)
                rc = 0
            except Exception as exc:
                err_tail = str(exc)
            bsig.worker_exited.emit(int(rc), err_tail)

        threading.Thread(target=_batch_proc_runner, name="shamela-ext-batch-ocr", daemon=True).start()

    def _on_batch_worker_event(self, evt):
        ev = evt.get("event")
        jid = int(evt.get("job_id") or 0)
        row = self._batch_job_to_row.get(jid, -1)

        if ev == "recovering" and row >= 0:
            self._set_batch_row_status(row, evt["message"])
            self.lbl_batch_status.setText(evt["message"])
        elif ev == "batch_job_starting" and row >= 0:
            idx = evt.get("job_index", 1)
            tot = evt.get("total_jobs", 1)
            title = self._batch_entries[row]["title"]
            self.prog_batch_book.setValue(0)
            self._set_batch_row_status(row, "جاري بدء التحويل ({}/{})...".format(idx, tot))
            self.lbl_batch_status.setText("الكتاب ({} من {}): «{}» — جاري التحليل والتحويل...".format(idx, tot, title))
            self.tbl_batch.scrollToItem(self.tbl_batch.item(row, self._COL_STATUS))

        elif ev == "started" and row >= 0:
            tp = max(1, int(evt.get("total_pages") or 1))
            done = int(evt.get("already_completed") or 0)
            self._batch_entries[row]["page_count"] = tp
            self._batch_row_done_pages[row] = done
            self.prog_batch_book.setValue(int(done * 100 / tp))
            self._update_overall_batch_progress()
            if done > 0:
                self._set_batch_row_status(row, "استئناف من الصفحة {} من {}...".format(evt.get("resumed_from_page", 1), tp))

        elif ev == "page_done" and row >= 0:
            tp = max(1, int(evt.get("total_pages") or 1))
            dp = int(evt.get("done_pages") or 0)
            self._batch_row_done_pages[row] = dp
            self.prog_batch_book.setValue(int(dp * 100 / tp))
            self._update_overall_batch_progress()
            tier = str(evt.get("engine_tier") or evt.get("method") or "ocr")
            tier_ar = _METHOD_LABELS_AR.get(tier, tier)
            self._set_batch_row_status(row, "صفحة {} من {} ({})".format(dp, tp, tier_ar))
            self.lbl_batch_status.setText(
                "«{}» — {}".format(self._batch_entries[row]["title"], self._format_page_progress(evt))
            )

        elif ev == "completed" and row >= 0:
            self.prog_batch_book.setValue(100)
            vlm_cnt = int(evt.get("advanced_vlm_pages") or 0)
            ms_cnt = int(evt.get("skipped_manuscript_pages") or 0)
            try:
                self._finalize_and_index_batch_book(row, vlm_cnt=vlm_cnt, ms_cnt=ms_cnt)
            except Exception as exc:
                self._batch_failed_count += 1
                self._set_batch_row_status(row, "فشلت المزامنة مع القاعدة: " + str(exc))

        elif ev == "paused" and row >= 0:
            dp = int(evt.get("done_pages") or 0)
            tp = max(1, int(evt.get("total_pages") or 1))
            self._batch_entries[row]["done_pages"] = dp
            self._set_batch_row_status(
                row,
                "متوقف مؤقتاً عند صفحة {} من {} (جاهز للاستئناف)".format(dp, tp),
            )

        elif ev == "error":
            msg = evt.get("message") or "خطأ غير معروف أثناء التحويل"
            if row >= 0:
                self._batch_failed_count += 1
                self._set_batch_row_status(row, "تعذر التحويل: " + msg)
            else:
                self.lbl_batch_status.setText("خطأ في عامل التحويل الدفعي: " + msg)

        elif ev == "batch_paused":
            # Mark remaining queued rows as paused/waiting cleanly
            for rem_jid, rem_row in self._batch_job_to_row.items():
                e = self._batch_entries[rem_row]
                if not e.get("shamela_book_id") and rem_row != row:
                    done_p = int(self._batch_row_done_pages.get(rem_row, 0))
                    if done_p > 0:
                        self._set_batch_row_status(rem_row, "متوقف مؤقتاً عند صفحة {} (جاهز للاستئناف)".format(done_p))
                    else:
                        self._set_batch_row_status(rem_row, "في الانتظار (جاهز للاستئناف)")
            self._batch_was_paused = True

    def _on_batch_worker_exited(self, rc, err_tail):
        paused = bool(getattr(self, "_batch_was_paused", False))
        self._batch_was_paused = False
        if rc != 0 and not paused and err_tail:
            self.lbl_batch_status.setText(
                "انتهى العامل الدفعي برمز ({}) بعد إضافة {} كتاب: {}".format(rc, self._batch_indexed_count, err_tail)
            )
            self._finish_batch_ui_state(paused=False, preserve_status=True)
            return
        self._finish_batch_ui_state(paused=paused)

    def _finish_batch_ui_state(self, paused=False, preserve_status=False):
        self._running = False
        self.btn_batch_pause.setEnabled(False)
        self.tbl_batch.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed | QAbstractItemView.SelectedClicked
        )
        shamela_sync.refresh_shamela_ui_caches()
        self._refresh_batch_selection_summary()
        self._set_busy_controls_locked(False)
        self._update_batch_selected_book_actions()

        if preserve_status:
            return
        if paused:
            self.lbl_batch_status.setText(
                "تم الإيقاف المؤقت الآمن وحفظ نقاط الاستئناف (أُضيف وفُهرس حتى الآن: {} كتاب). اضغط «بدء تحويل وإضافة الكتب المحددة» للاستئناف.".format(
                    self._batch_indexed_count
                )
            )
        else:
            self.prog_batch_total.setValue(100 if self._batch_indexed_count > 0 and self._batch_failed_count == 0 else self.prog_batch_total.value())
            if self._batch_failed_count > 0:
                self.lbl_batch_status.setText(
                    "اكتملت معالجة المجلد: أُضيف وفُهرس {} كتاب بنجاح في الشاملة، وتعذّر {} كتاب (راجع عمود الحالة).".format(
                        self._batch_indexed_count, self._batch_failed_count
                    )
                )
            else:
                self.lbl_batch_status.setText(
                    "اكتملت إضافة وفهرسة جميع الكتب المحددة ({} كتاب) بنجاح في المكتبة الشاملة (تجدها فوراً في خانة «المضافة» وفي البحث).".format(
                        self._batch_indexed_count
                    )
                )

    # ------------------------------------------------------------------
    # Single Book Import & PDF -> TXT Conversion
    # ------------------------------------------------------------------

    def _update_import_fields(self):
        is_only_pdf = self.rb_pdf.isChecked()
        need_pdf = is_only_pdf or self.rb_pair.isChecked()
        need_txt = self.rb_txt.isChecked() or self.rb_pair.isChecked()
        for w in (self.lbl_imp_pdf, self.ed_imp_pdf, self.btn_imp_pdf):
            w.setVisible(need_pdf)
        for w in (self.lbl_imp_txt, self.ed_imp_txt, self.btn_imp_txt):
            w.setVisible(need_txt)
        for w in (self.lbl_imp_ocr_mode, self.cmb_imp_ocr_mode, self.chk_imp_skip_ms):
            w.setVisible(is_only_pdf)

    def _suggest_title_from_path(self, file_path):
        if not self.ed_title.text().strip() and file_path:
            base = os.path.splitext(os.path.basename(file_path))[0].replace("_", " ").strip()
            self.ed_title.setText(base)

    def _pick_import_pdf(self):
        p, _ = QFileDialog.getOpenFileName(self, "اختيار ملف PDF", "", "PDF Files (*.pdf)")
        if p:
            self.ed_imp_pdf.setText(p)
            self._suggest_title_from_path(p)

    def _pick_import_txt(self):
        p, _ = QFileDialog.getOpenFileName(self, "اختيار ملف TXT", "", "Text Files (*.txt)")
        if p:
            self.ed_imp_txt.setText(p)
            self._suggest_title_from_path(p)

    def _pick_conv_pdf(self):
        p, _ = QFileDialog.getOpenFileName(self, "اختيار ملف PDF للتحويل", "", "PDF Files (*.pdf)")
        if p:
            previous = self.ed_conv_pdf.text().strip()
            self.ed_conv_pdf.setText(p)
            if previous != p or not self.ed_conv_txt.text().strip():
                self.ed_conv_txt.setText(os.path.splitext(p)[0] + ".txt")

    def _pick_conv_out_txt(self):
        p, _ = QFileDialog.getSaveFileName(self, "حفظ ملف TXT الناتج", self.ed_conv_txt.text(), "Text Files (*.txt)")
        if p:
            self.ed_conv_txt.setText(p)

    def _request_pause(self):
        if self._stop_file:
            try:
                with io.open(self._stop_file, "w", encoding="utf-8") as f:
                    f.write("stop")
            except OSError as exc:
                customs.customMessage("تعذر طلب الإيقاف المؤقت", str(exc))

    def _format_page_progress(self, evt):
        tp = max(1, int(evt.get("total_pages") or 1))
        pno = evt.get("page")
        tier = str(evt.get("engine_tier") or evt.get("method") or "ocr")
        tier_ar = _METHOD_LABELS_AR.get(tier, tier)
        vlm_cnt = int(evt.get("advanced_vlm_pages") or 0)
        qalam_cnt = int(evt.get("qalam_pages") or 0)
        waraqa_cnt = int(evt.get("waraqa_pages") or 0)
        ms_cnt = int(evt.get("skipped_manuscript_pages") or 0)
        provider = str(evt.get("provider") or "").lower()
        hw_short = "GPU" if any(k in provider for k in ("vulkan", "gpu", "directml")) else "CPU"
        if evt.get("on_battery"):
            hw_short += " • بطارية"
        return (
            "صفحة {} من {} ({} • {}) — الإحصاء: [Nuqta: {} | Qalam: {} | Waraqa: {} | تخطي مخطوطات: {}]".format(
                pno, tp, tier_ar, hw_short, vlm_cnt, qalam_cnt, waraqa_cnt, ms_cnt
            )
        )

    def _run_ocr_subprocess(self, job_id, stop_file, signals, skip_manuscripts=True, after_ocr_fn=None):
        py_exe = _ext_python_exe()
        db_path = shamela_sync.get_ext_db_path()
        if not os.path.isfile(py_exe):
            signals.failed.emit("بيئة التشغيل المعزولة لـ OCR غير موجودة: " + py_exe)
            return

        skip_flag = "1" if skip_manuscripts else "0"

        def worker():
            try:
                cmd = [
                    py_exe, "-B", "-X", "utf8", "-m", "shamela_ocr_worker",
                    "--command", "run-job",
                    "--db", db_path,
                    "--job-id", str(job_id),
                    "--stop-file", stop_file,
                    "--skip-manuscripts", skip_flag,
                ]
                last_evt = {}
                pct = 0
                for evt in _run_worker_events(cmd, stop_file):
                    last_evt = evt
                    ev_type = evt.get("event")
                    if ev_type == "recovering":
                        signals.progress.emit(pct, evt["message"])
                    elif ev_type == "started":
                        res_p = evt.get("resumed_from_page", 1)
                        tp = max(1, int(evt.get("total_pages") or 1))
                        done = int(evt.get("already_completed") or 0)
                        hw_lbl = (evt.get("hardware") or {}).get("label_ar") or ""
                        prefix = ("[" + hw_lbl + "] ") if hw_lbl else ""
                        msg = prefix + (
                            "استئناف التحويل من الصفحة {} من أصل {}...".format(res_p, tp)
                            if done > 0
                            else "بدء تحليل وتحويل {} صفحة...".format(tp)
                        )
                        signals.progress.emit(int(done * 100 / tp), msg)
                    elif ev_type == "page_done":
                        tp = max(1, int(evt.get("total_pages") or 1))
                        dp = int(evt.get("done_pages") or 0)
                        pct = int(dp * 100 / tp)
                        signals.progress.emit(pct, self._format_page_progress(evt))
                if last_evt.get("event") == "paused":
                    signals.paused.emit(last_evt)
                    return
                if last_evt.get("event") != "completed":
                    signals.failed.emit(last_evt.get("message") or "لم يكتمل استخراج الصفحات")
                    return

                if after_ocr_fn:
                    res_payload = after_ocr_fn(last_evt)
                    signals.finished_ok.emit(res_payload)
                else:
                    signals.finished_ok.emit(last_evt)
            except Exception as exc:
                signals.failed.emit(str(exc))

        t = threading.Thread(target=worker, name="shamela-ext-ocr-ui", daemon=True)
        t.start()

    def _start_convert_only(self):
        if self._running or self._scanning_folder:
            return
        pdf_path = self.ed_conv_pdf.text().strip()
        out_txt = self.ed_conv_txt.text().strip()
        if not pdf_path or not os.path.isfile(pdf_path):
            customs.customMessage("تنبيه", "يرجى اختيار ملف PDF صالح أولاً.")
            return
        if not out_txt:
            customs.customMessage("تنبيه", "يرجى تحديد مسار ملف TXT الناتج.")
            return

        if not out_txt.lower().endswith(".txt"):
            customs.customMessage("تنبيه", "اختر ملفاً مستقلاً بامتداد .txt")
            return
        selected_mode = str(self.cmb_conv_ocr_mode.currentData() or "cpu_fast")
        skip_ms = bool(self.chk_conv_skip_ms.isChecked())
        self._stop_file = None
        self._running = True

        self._set_busy_controls_locked(True)
        self.btn_conv_pause.setEnabled(False)
        self.btn_conv_review.setEnabled(False)
        self.lbl_conv_status.setText("جارٍ التحقق من الملف وتجهيز نقطة الاستئناف…")
        self.prog_conv.setValue(0)

        sig = _WorkerSignals(self)
        sig.progress.connect(lambda pct, msg: (self.prog_conv.setValue(pct), self.lbl_conv_status.setText(msg)))

        def on_done(evt):
            self._running = False
            self._set_busy_controls_locked(False)
            self.btn_conv_pause.setEnabled(False)
            self.btn_conv_review.setEnabled(True)
            self.prog_conv.setValue(100)
            vlm_cnt = int((evt or {}).get("advanced_vlm_pages") or 0)
            ms_cnt = int((evt or {}).get("skipped_manuscript_pages") or 0)
            self.lbl_conv_status.setText(
                "اكتمل التحويل بنجاح (صفحات Nuqta: {} • صور مخطوطات متخطاة: {}) وحُفظ الملف النصي في: {}".format(
                    vlm_cnt, ms_cnt, out_txt
                )
            )

        def on_paused(evt):
            self._running = False
            self._set_busy_controls_locked(False)
            self.btn_conv_pause.setEnabled(False)
            self.lbl_conv_status.setText(
                "توقف مؤقت آمن عند الصفحة {} من {} (Nuqta: {} • مخطوطات متخطاة: {}). اضغط «بدء التحويل» للاستئناف من الصفحة {}.".format(
                    evt.get("done_pages"),
                    evt.get("total_pages"),
                    evt.get("advanced_vlm_pages", 0),
                    evt.get("skipped_manuscript_pages", 0),
                    evt.get("next_resume_page"),
                )
            )

        def on_fail(msg):
            self._running = False
            self._set_busy_controls_locked(False)
            self.btn_conv_pause.setEnabled(False)
            self.lbl_conv_status.setText("تعذر إتمام التحويل: " + msg)
            customs.customMessage("خطأ في التحويل", msg)

        sig.finished_ok.connect(on_done)
        sig.paused.connect(on_paused)
        sig.failed.connect(on_fail)
        self._conv_sig = sig
        store = self.store

        def prepared(uid, job_id, stop):
            self._last_conv_uid = uid
            self._last_conv_txt = out_txt
            self._stop_file = stop
            self.btn_conv_pause.setEnabled(True)
            self._run_ocr_subprocess(job_id, stop, sig, skip_manuscripts=skip_ms)

        sig.prepared.connect(prepared, Qt.QueuedConnection)

        def prepare():
            try:
                src, _ = store.register_layer1_source(
                    book_title=os.path.splitext(os.path.basename(pdf_path))[0],
                    source_type="pdf_to_txt_only", pdf_path=pdf_path, allow_reuse_for_conversion=True,
                    conversion_mode=selected_mode, skip_manuscripts=skip_ms)
                uid = src["book_uid"]
                job = store.create_or_resume_job(
                    uid, job_kind="pdf_to_txt", ocr_mode=selected_mode, out_txt_path=out_txt,
                    job_options={"skip_manuscripts": skip_ms, "release": "cpu-2"})
                stop = os.path.join(store.vault_dir, uid, "pause.flag")
                if os.path.exists(stop):
                    os.remove(stop)
                sig.prepared.emit(uid, job["job_id"], stop)
            except Exception as exc:
                sig.failed.emit(str(exc))

        threading.Thread(target=prepare, name="shamela-conversion-prepare", daemon=True).start()

    def _review_converted_txt(self):
        if not self._last_conv_uid:
            return

        def on_resync(buid):
            if self._last_conv_txt:
                self.store.export_layer4_txt(buid, self._last_conv_txt)
                self.lbl_conv_status.setText("تم تحديث ملف TXT وفق مراجعة الطبقة الثالثة: " + self._last_conv_txt)

        dlg = Layer3ReviewDialog(self, self._last_conv_uid, on_resync_callback=on_resync)
        dlg.show()

    def _start_import(self):
        if self._running or self._scanning_folder:
            return
        is_pdf = self.rb_pdf.isChecked()
        is_txt = self.rb_txt.isChecked()
        is_pair = self.rb_pair.isChecked()

        pdf_path = self.ed_imp_pdf.text().strip() if (is_pdf or is_pair) else None
        txt_path = self.ed_imp_txt.text().strip() if (is_txt or is_pair) else None
        title = self.ed_title.text().strip()

        if (is_pdf or is_pair) and (not pdf_path or not os.path.isfile(pdf_path)):
            customs.customMessage("تنبيه", "يرجى اختيار ملف PDF صالح.")
            return
        if (is_txt or is_pair) and (not txt_path or not os.path.isfile(txt_path)):
            customs.customMessage("تنبيه", "يرجى اختيار ملف TXT صالح.")
            return
        if not title:
            customs.customMessage("تنبيه", "يرجى إدخال اسم الكتاب.")
            return

        cat_id = int(self.cmb_cat.currentData() or 39)
        author_name = self.ed_author.text().strip()
        death_str = self.ed_death.text().strip()
        author_death = int(death_str) if death_str.isdigit() else None
        edition_label = self.ed_edition.text().strip()
        source_type = "pdf_txt" if is_pair else ("pdf" if is_pdf else "txt")

        resumed_src = None
        if source_type == "pdf":
            sha = shamela_sync.sha256_file(pdf_path)
            for b in self.store.list_custom_books(include_conversion_only=False):
                if (
                    b.get("source_type") == "pdf" and b.get("pdf_sha256") == sha
                    and b.get("edition_label") == edition_label
                    and b.get("sync_state") in ("pending", "converting", "paused", "ready_unindexed", "failed")
                ):
                    resumed_src = b
                    break

        try:
            if resumed_src:
                src = resumed_src
            else:
                src, _ = self.store.register_layer1_source(
                    book_title=title,
                    source_type=source_type,
                    category_id=cat_id,
                    author_name=author_name,
                    author_death=author_death,
                    edition_label=edition_label,
                    pdf_path=pdf_path,
                    txt_path=txt_path,
                )
        except Exception as exc:
            customs.customMessage("منع التكرار / تنبيه", str(exc))
            return

        book_uid = src["book_uid"]
        self._last_import_uid = book_uid

        if source_type in ("txt", "pdf_txt"):
            self._running = True
            self._set_busy_controls_locked(True)
            self.prog_imp.setValue(10)
            self.lbl_imp_status.setText("جاري قراءة النص وتجهيز الصفحات في الخلفية...")

            home_dir = shamela_sync.get_shamela_home()
            sig = _WorkerSignals(self)

            def _bg_ingest_txt():
                try:
                    bg_store = shamela_sync.get_layers_store(home_dir)
                    pdf_pages = _pdf_page_count(pdf_path) if source_type == "pdf_txt" else None
                    page_cnt, _toc_cnt = txt_ingestor.ingest_txt_into_layers(
                        bg_store, book_uid, txt_path, pdf_page_count=pdf_pages, run_layer3=False
                    )
                    sig.finished_ok.emit({"page_count": page_cnt})
                except Exception as exc:
                    sig.failed.emit(str(exc))

            def _on_ingest_ready(_evt):
                try:
                    self.prog_imp.setValue(35)
                    self.lbl_imp_status.setText("اكتمل تجهيز الصفحات؛ جاري المزامنة الذرية مع قاعدة وفهارس الشاملة...")
                    book_id = shamela_sync.sync_book_to_shamela(
                        book_uid,
                        progress_cb=lambda p, m: (
                            self.prog_imp.setValue(35 + int(p * 0.65)),
                            self.lbl_imp_status.setText(m),
                            QApplication.processEvents(),
                        ),
                    )
                    self._last_import_book_id = book_id
                    self.btn_imp_review.setEnabled(True)
                    self.btn_imp_open.setEnabled(True)
                except Exception as exc:
                    self.lbl_imp_status.setText("فشلت إضافة الكتاب: " + str(exc))
                    customs.customMessage("خطأ", str(exc))
                finally:
                    self._running = False
                    self._set_busy_controls_locked(False)

            def _on_ingest_fail(msg):
                self._running = False
                self._set_busy_controls_locked(False)
                self.lbl_imp_status.setText("فشلت قراءة الملف النصي: " + msg)
                customs.customMessage("خطأ", msg)

            sig.finished_ok.connect(_on_ingest_ready)
            sig.failed.connect(_on_ingest_fail)
            self._txt_sig = sig
            threading.Thread(target=_bg_ingest_txt, name="shamela-ext-txt-ingest", daemon=True).start()
            return

        selected_mode = str(self.cmb_imp_ocr_mode.currentData() or "smart_hybrid")
        skip_ms = bool(self.chk_imp_skip_ms.isChecked())
        try:
            job = self.store.create_or_resume_job(
                book_uid,
                job_kind="import_book",
                ocr_mode=selected_mode,
                job_options={"skip_manuscripts": skip_ms, "release": "1.4"},
            )
        except Exception as exc:
            customs.customMessage("تنبيه", str(exc))
            return
        self._stop_file = os.path.join(self.store.vault_dir, book_uid, "pause.flag")
        try:
            if os.path.exists(self._stop_file):
                os.remove(self._stop_file)
        except OSError as exc:
            customs.customMessage("تعذر الاستئناف", str(exc))
            return
        self._running = True

        self._set_busy_controls_locked(True)
        self.btn_imp_pause.setEnabled(True)
        self.btn_imp_review.setEnabled(False)
        self.btn_imp_open.setEnabled(False)

        sig = _WorkerSignals(self)
        sig.progress.connect(
            lambda pct, msg: (self.prog_imp.setValue(int(pct * 0.85)), self.lbl_imp_status.setText(msg))
        )

        def on_ocr_finished(evt):
            try:
                vlm_cnt = int((evt or {}).get("advanced_vlm_pages") or 0)
                ms_cnt = int((evt or {}).get("skipped_manuscript_pages") or 0)
                self.lbl_imp_status.setText(
                    "اكتمل استخراج الصفحات (Nuqta: {} صفحة • صور مخطوطات متخطاة: {})؛ جاري المزامنة الذرية مع قاعدة وفهارس الشاملة...".format(
                        vlm_cnt, ms_cnt
                    )
                )
                QApplication.processEvents()
                pages_txt = self.store.iter_rendered_text(book_uid)
                toc = txt_ingestor.extract_toc_from_pages(pages_txt)
                if toc:
                    self.store.save_toc_entries(book_uid, toc)
                book_id = shamela_sync.sync_book_to_shamela(
                    book_uid,
                    progress_cb=lambda p, m: (
                        self.prog_imp.setValue(85 + int(p * 0.15)),
                        self.lbl_imp_status.setText(m),
                        QApplication.processEvents(),
                    ),
                )
                self._last_import_book_id = book_id
                self.prog_imp.setValue(100)
                self.lbl_imp_status.setText(
                    "اكتملت إضافة الكتاب وفهرسته بنجاح (رقم الكتاب: {} • صفحات Nuqta: {} • مخطوطات متخطاة: {}).".format(
                        book_id, vlm_cnt, ms_cnt
                    )
                )
                self.btn_imp_review.setEnabled(True)
                self.btn_imp_open.setEnabled(True)
            except Exception as exc:
                self.lbl_imp_status.setText("فشلت المزامنة مع القاعدة: " + str(exc))
                customs.customMessage("خطأ في المزامنة", str(exc))
            finally:
                self._running = False
                self._set_busy_controls_locked(False)
                self.btn_imp_pause.setEnabled(False)

        def on_paused(evt):
            self._running = False
            self._set_busy_controls_locked(False)
            self.btn_imp_pause.setEnabled(False)
            self.lbl_imp_status.setText(
                "توقف مؤقت آمن عند الصفحة {} من {} (Nuqta: {} • مخطوطات متخطاة: {}). اضغط «بدء الإضافة» مجدداً للاستئناف من الصفحة {}.".format(
                    evt.get("done_pages"),
                    evt.get("total_pages"),
                    evt.get("advanced_vlm_pages", 0),
                    evt.get("skipped_manuscript_pages", 0),
                    evt.get("next_resume_page"),
                )
            )

        def on_fail(msg):
            self._running = False
            self._set_busy_controls_locked(False)
            self.btn_imp_pause.setEnabled(False)
            self.lbl_imp_status.setText("تعذر إتمام العملية: " + msg)
            customs.customMessage("خطأ", msg)

        sig.finished_ok.connect(on_ocr_finished)
        sig.paused.connect(on_paused)
        sig.failed.connect(on_fail)
        self._imp_sig = sig
        self._run_ocr_subprocess(job["job_id"], self._stop_file, sig, skip_manuscripts=skip_ms)

    def _open_review(self, book_uid):
        if not book_uid:
            return
        dlg = Layer3ReviewDialog(
            self,
            book_uid,
            on_resync_callback=lambda _u: self.lbl_imp_status.setText(
                "تم تحديث الطبقة الرابعة وإعادة فهرسة الكتاب في الشاملة بنجاح."
            ),
        )
        dlg.show()

    def _open_imported_book(self):
        if not self._last_import_book_id or not self.main_window:
            return
        try:
            self.main_window.showBook(int(self._last_import_book_id), 1)
        except Exception:
            try:
                self.main_window.showBook(int(self._last_import_book_id))
            except Exception:
                pass
