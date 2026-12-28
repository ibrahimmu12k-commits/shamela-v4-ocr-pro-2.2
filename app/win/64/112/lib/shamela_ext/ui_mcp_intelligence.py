# -*- coding: utf-8 -*-
"""Shamela-Native «الذكاء» Window: Official Local MCP Server & ChatGPT Connection Manager.

Replaces ONLY the behavior of Shamela's «الذكاء» toolbar button while preserving its
exact name («الذكاء»), position (index 3), icon (:/icons/ai.png), and visual design.
Provides zero local LLM or chat UI; strictly manages the read-only Local MCP Server
and official OpenAI ChatGPT connection mechanisms.
"""
from __future__ import print_function

import json
import os
import socket
import subprocess
import threading
import urllib.request

from qtpy.QtCore import Qt, QObject, QTimer, Signal
from qtpy.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

import customs
from shamela_ext import mcp_cred_store, shamela_sync

MCP_HOST = "127.0.0.1"
MCP_PORT = 18755
MCP_URL = "http://{}:{}/mcp".format(MCP_HOST, MCP_PORT)
HEALTH_URL = "http://{}:{}/health".format(MCP_HOST, MCP_PORT)

_server_proc = None
_tunnel_proc = None


def _ext_python_exe():
    return os.path.join(shamela_sync.get_shamela_home(), "ext_runtime", "python", "python.exe")


def _tunnel_client_exe():
    return os.path.join(shamela_sync.get_shamela_home(), "ext_runtime", "bin", "tunnel-client.exe")


def _tcp_port_open(host, port, timeout=0.15):
    sock = None
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
        return True
    except Exception:
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def probe_local_mcp_health(timeout=0.5):
    if not _tcp_port_open(MCP_HOST, MCP_PORT, timeout=min(0.15, float(timeout))):
        return None
    try:
        req = urllib.request.Request(HEALTH_URL, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


class _StatusProbeSignals(QObject):
    probed = Signal(object, bool)


def _mcp_server_script():
    return os.path.join(shamela_sync.get_shamela_home(), "ext_runtime", "src", "shamela_mcp_server.py")


def _clean_ext_env():
    env = dict(os.environ)
    for k in list(env.keys()):
        ku = k.upper()
        if ku.startswith("PYTHON") or ku in ("TCL_LIBRARY", "TK_LIBRARY"):
            del env[k]
    return env


def start_local_mcp_http():
    global _server_proc
    if probe_local_mcp_health() is not None:
        return True
    py_exe = _ext_python_exe()
    srv_py = _mcp_server_script()
    if not os.path.isfile(py_exe) or not os.path.isfile(srv_py):
        raise RuntimeError("بيئة خادم MCP غير موجودة: " + py_exe)
    mcp_cred_store.ensure_local_bearer_token(rotate=False)
    home = shamela_sync.get_shamela_home()
    cmd = [
        py_exe, "-B", "-X", "utf8", srv_py,
        "--shamela-home", home,
        "--transport", "http",
        "--host", MCP_HOST,
        "--port", str(MCP_PORT),
    ]
    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    _server_proc = subprocess.Popen(
        cmd,
        env=_clean_ext_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=cflags,
    )
    return True


def stop_local_mcp_http():
    global _server_proc
    stop_secure_tunnel()
    if _server_proc is not None:
        try:
            _server_proc.terminate()
            _server_proc.wait(3)
        except Exception:
            try:
                _server_proc.kill()
            except Exception:
                pass
        _server_proc = None


def start_secure_tunnel():
    global _tunnel_proc
    if _tunnel_proc is not None and _tunnel_proc.poll() is None:
        return True
    t_exe = _tunnel_client_exe()
    if not os.path.isfile(t_exe):
        raise RuntimeError("عميل النفق الرسمي tunnel-client.exe غير موجود في ext_runtime\\bin")
    tid = (mcp_cred_store.get_secret(mcp_cred_store.TARGET_TUNNEL_ID) or "").strip()
    tkey = (mcp_cred_store.get_secret(mcp_cred_store.TARGET_TUNNEL_KEY) or "").strip()
    if not tid or not tkey:
        raise ValueError("يرجى حفظ معرّف النفق (Tunnel ID) ومفتاح OpenAI Control Plane أولاً.")
    if not (tid.startswith("tunnel_") or tid.startswith("tun_")):
        raise ValueError(
            "معرّف النفق المحفوظ لا يبدو صالحاً (يجب أن يبدأ بـ tunnel_ أو tun_ من platform.openai.com/settings/organization/tunnels)."
        )
    if not tkey.startswith("sk-"):
        raise ValueError(
            "مفتاح OpenAI Control Plane المحفوظ لا يبدو صالحاً (يجب أن يبدأ بـ sk- وبصلاحية Tunnels Read/Use)."
        )

    py_exe = _ext_python_exe().replace("\\", "/")
    srv_py = _mcp_server_script().replace("\\", "/")
    home = shamela_sync.get_shamela_home().replace("\\", "/")
    stdio_cmd = subprocess.list2cmdline([py_exe, "-B", srv_py, "--shamela-home", home, "--transport", "stdio"])

    env = _clean_ext_env()
    env["CONTROL_PLANE_API_KEY"] = tkey
    env["CONTROL_PLANE_TUNNEL_ID"] = tid
    env["PYTHONUTF8"] = "1"

    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    _tunnel_proc = subprocess.Popen(
        [
            t_exe, "run",
            "--control-plane.tunnel-id", tid,
            "--control-plane.api-key", "env:CONTROL_PLANE_API_KEY",
            "--mcp.command", stdio_cmd,
            "--health.listen-addr", "127.0.0.1:0",
            "--mcp.stdio-failure-policy", "restart",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=cflags,
    )
    return True


def stop_secure_tunnel():
    global _tunnel_proc
    if _tunnel_proc is not None:
        try:
            _tunnel_proc.terminate()
            _tunnel_proc.wait(2)
        except Exception:
            try:
                _tunnel_proc.kill()
            except Exception:
                pass
        _tunnel_proc = None


def is_tunnel_running():
    return _tunnel_proc is not None and _tunnel_proc.poll() is None


class McpIntelligenceDialog(customs.CustomDialog):
    """Minimal, Shamela-native Local MCP Plugin Manager for ChatGPT."""

    def __init__(self, parent=None):
        super(McpIntelligenceDialog, self).__init__(
            parent, fixed=False, geometry_name="shamela_ext_mcp_manager", icon=":/icons/ai.png"
        )
        self.setLayoutDirection(Qt.RightToLeft)
        self.setWindowTitle("الذكاء — الربط الرسمي مع ChatGPT عبر Local MCP")
        self.resize(660, 470)
        self._build_ui()
        self._probe_in_flight = False
        self._probe_sig = _StatusProbeSignals(self)
        self._probe_sig.probed.connect(self._apply_status)
        self._timer = QTimer(self)
        self._timer.setInterval(2500)
        self._timer.timeout.connect(self.refresh_status)
        # Timer runs ONLY while the dialog is visible (started in showEvent, stopped in hideEvent/closeEvent).

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # 1. Server Status Box
        grp_status = QGroupBox("حالة خادم MCP المحلي (للقراءة والبحث العلمي فقط)")
        s_lay = QVBoxLayout(grp_status)

        self.lbl_state = QLabel("جاري فحص حالة الخادم...")
        s_lay.addWidget(self.lbl_state)

        self.lbl_books = QLabel("")
        s_lay.addWidget(self.lbl_books)

        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("تشغيل الخادم المحلي")
        self.btn_stop = QPushButton("إيقاف الخادم")
        self.btn_rotate = QPushButton("إعادة تدوير رمز الأمان")
        self.btn_copy_url = QPushButton("نسخ رابط MCP المحلي")
        self.btn_copy_tok = QPushButton("نسخ رمز المصادقة (Bearer)")
        self.btn_copy_stdio = QPushButton("نسخ أمر stdio")

        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_rotate.clicked.connect(self._on_rotate)
        self.btn_copy_url.clicked.connect(lambda: self._copy_text(MCP_URL, "تم نسخ عنوان الخادم المحلي."))
        self.btn_copy_tok.clicked.connect(self._on_copy_token)
        self.btn_copy_stdio.clicked.connect(self._on_copy_stdio)

        for b in (self.btn_start, self.btn_stop, self.btn_rotate, self.btn_copy_url, self.btn_copy_tok, self.btn_copy_stdio):
            btn_row.addWidget(b)
        s_lay.addLayout(btn_row)
        root.addWidget(grp_status)

        # 2. Official OpenAI Secure MCP Tunnel Box (Outbound-only HTTPS, zero inbound ports)
        grp_tunnel = QGroupBox("النفق الرسمي الآمن لـ ChatGPT (OpenAI Secure MCP Tunnel — اتصال HTTPS صادر فقط)")
        t_grid = QGridLayout(grp_tunnel)

        t_grid.addWidget(QLabel("معرّف النفق (Tunnel ID):"), 0, 0)
        self.ed_tid = QLineEdit()
        self.ed_tid.setPlaceholderText("مثال: tunnel_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx (من platform.openai.com)")
        saved_tid = mcp_cred_store.get_secret(mcp_cred_store.TARGET_TUNNEL_ID)
        if saved_tid:
            self.ed_tid.setText(saved_tid)
        t_grid.addWidget(self.ed_tid, 0, 1, 1, 2)

        t_grid.addWidget(QLabel("مفتاح Control Plane API:"), 1, 0)
        self.ed_tkey = QLineEdit()
        self.ed_tkey.setEchoMode(QLineEdit.Password)
        self.ed_tkey.setPlaceholderText("مفتاح بصلاحية Tunnels Read/Use من platform.openai.com")
        if mcp_cred_store.get_secret(mcp_cred_store.TARGET_TUNNEL_KEY):
            self.ed_tkey.setPlaceholderText("محفوظ بأمان في مخزن أسرار Windows (أدخل مفتاحاً جديداً للتحديث)")
        t_grid.addWidget(self.ed_tkey, 1, 1, 1, 2)

        t_btns = QHBoxLayout()
        self.btn_save_cred = QPushButton("حفظ بيانات النفق بأمان")
        self.btn_tunnel_start = QPushButton("تشغيل ربط ChatGPT")
        self.btn_tunnel_stop = QPushButton("إيقاف النفق")
        self.lbl_tunnel_state = QLabel("حالة النفق: متوقف")

        self.btn_save_cred.clicked.connect(self._on_save_tunnel_creds)
        self.btn_tunnel_start.clicked.connect(self._on_start_tunnel)
        self.btn_tunnel_stop.clicked.connect(self._on_stop_tunnel)

        t_btns.addWidget(self.btn_save_cred)
        t_btns.addWidget(self.btn_tunnel_start)
        t_btns.addWidget(self.btn_tunnel_stop)
        t_btns.addStretch(1)
        t_btns.addWidget(self.lbl_tunnel_state)
        t_grid.addLayout(t_btns, 2, 0, 1, 3)
        root.addWidget(grp_tunnel)

        # 3. Concise Official Steps
        grp_steps = QGroupBox("خطوات الربط الرسمية مع ChatGPT (Windows 11)")
        st_lay = QVBoxLayout(grp_steps)
        guide = QPlainTextEdit()
        guide.setReadOnly(True)
        guide.setPlainText(
            "1. للتشغيل عبر النفق الرسمي لـ OpenAI (دون فتح أي منافذ عامة للإنترنت):\n"
            "   - أنشئ نفقاً من إعدادات المنظمة (platform.openai.com -> Settings -> Tunnels) واحفظ Tunnel ID والمفتاح أعلاه ثم اضغط «تشغيل ربط ChatGPT».\n"
            "   - في تطبيق ChatGPT (فعّل Developer Mode من الإعدادات)، اختر Plugins / Connectors -> Add custom MCP server -> Connection: Tunnel وحدد معرّف النفق.\n"
            "2. للعملاء المحليين على نفس الجهاز (مثل OpenAI Codex / MCP Inspector):\n"
            "   - استخدم أمر stdio المباشر عبر زر «نسخ أمر stdio»، أو اتصل محلياً بالعنوان "
            + MCP_URL
            + " مع رمز المصادقة Bearer.\n"
            "3. أي كتاب جديد يُضاف عبر خانة «إضافة كتب» يصبح متاحاً للبحث في ChatGPT تلقائياً فور اكتمال فهرسته دون إعادة الربط."
        )
        st_lay.addWidget(guide)
        root.addWidget(grp_steps, 1)

    def _copy_text(self, value, notice):
        QApplication.clipboard().setText(value)
        self.lbl_books.setText(notice)

    def _on_copy_token(self):
        tok = mcp_cred_store.ensure_local_bearer_token(rotate=False)
        self._copy_text(tok, "تم نسخ رمز المصادقة (Bearer) إلى الحافظة.")

    def _on_copy_stdio(self):
        py_exe = _ext_python_exe()
        srv_py = _mcp_server_script()
        home = shamela_sync.get_shamela_home()
        cmd = '"{}" -B -X utf8 "{}" --shamela-home "{}" --transport stdio'.format(py_exe, srv_py, home)
        self._copy_text(cmd, "تم نسخ أمر التشغيل القياسي (stdio) إلى الحافظة.")

    def _on_start(self):
        try:
            start_local_mcp_http()
            self.lbl_state.setText("جاري بدء تشغيل الخادم المحلي وتحميل محرك فهارس Lucene...")
        except Exception as exc:
            customs.customMessage("خطأ", mcp_cred_store.redact_secrets(exc))

    def _on_stop(self):
        stop_local_mcp_http()
        self.refresh_status()

    def _on_rotate(self):
        mcp_cred_store.ensure_local_bearer_token(rotate=True)
        self.lbl_books.setText("تم تدوير رمز المصادقة الآمن في مخزن أسرار Windows فوراً.")

    def _on_save_tunnel_creds(self):
        tid = self.ed_tid.text().strip()
        tkey = self.ed_tkey.text().strip()
        try:
            if tid:
                mcp_cred_store.set_secret(mcp_cred_store.TARGET_TUNNEL_ID, tid)
            if tkey:
                mcp_cred_store.set_secret(mcp_cred_store.TARGET_TUNNEL_KEY, tkey)
                self.ed_tkey.clear()
                self.ed_tkey.setPlaceholderText("محفوظ بأمان في مخزن أسرار Windows")
            self.lbl_tunnel_state.setText("حالة النفق: حُفظت البيانات في مخزن Windows")
        except Exception as exc:
            customs.customMessage("خطأ", mcp_cred_store.redact_secrets(exc))

    def _on_start_tunnel(self):
        try:
            start_secure_tunnel()
            self.refresh_status()
        except Exception as exc:
            customs.customMessage("تنبيه الربط الرسمي", mcp_cred_store.redact_secrets(exc))

    def _on_stop_tunnel(self):
        stop_secure_tunnel()
        self.refresh_status()

    def showEvent(self, event):
        super(McpIntelligenceDialog, self).showEvent(event)
        if not self._timer.isActive():
            self._timer.start()
        self.refresh_status()

    def hideEvent(self, event):
        if self._timer.isActive():
            self._timer.stop()
        super(McpIntelligenceDialog, self).hideEvent(event)

    def closeEvent(self, event):
        if self._timer.isActive():
            self._timer.stop()
        super(McpIntelligenceDialog, self).closeEvent(event)

    def _apply_status(self, info, tunnel_ok):
        self._probe_in_flight = False
        if info:
            self.lbl_state.setText(
                "الحالة: يعمل محلياً ({}) • وضع القراءة فقط • الإصدار {}".format(
                    MCP_URL, info.get("server_version", "1.0.0")
                )
            )
            self.lbl_books.setText(
                "الكتب الجاهزة للبحث حالياً: {} كتاب • الصفحات المفهرسة في Lucene: {} صفحة".format(
                    info.get("ready_books_on_disk", 0), info.get("lucene_page_docs", 0)
                )
            )
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(True)
        else:
            self.lbl_state.setText("الحالة: الخادم المحلي (HTTP) متوقف • وضع stdio جاهز عند الطلب")
            self.btn_start.setEnabled(True)
            self.btn_stop.setEnabled(False)

        if tunnel_ok:
            self.lbl_tunnel_state.setText("حالة النفق الرسمي: متصل (Outbound HTTPS)")
            self.btn_tunnel_start.setEnabled(False)
            self.btn_tunnel_stop.setEnabled(True)
        else:
            self.lbl_tunnel_state.setText("حالة النفق الرسمي: متوقف")
            self.btn_tunnel_start.setEnabled(True)
            self.btn_tunnel_stop.setEnabled(False)

    def refresh_status(self):
        tunnel_ok = is_tunnel_running()
        if tunnel_ok:
            self.lbl_tunnel_state.setText("حالة النفق الرسمي: متصل (Outbound HTTPS)")
            self.btn_tunnel_start.setEnabled(False)
            self.btn_tunnel_stop.setEnabled(True)
        else:
            self.lbl_tunnel_state.setText("حالة النفق الرسمي: متوقف")
            self.btn_tunnel_start.setEnabled(True)
            self.btn_tunnel_stop.setEnabled(False)

        if self._probe_in_flight:
            return
        self._probe_in_flight = True

        def _bg_probe():
            info = None
            try:
                info = probe_local_mcp_health(timeout=0.5)
            except Exception:
                info = None
            try:
                self._probe_sig.probed.emit(info, is_tunnel_running())
            except Exception:
                self._probe_in_flight = False

        t = threading.Thread(target=_bg_probe, name="shamela-ext-mcp-probe", daemon=True)
        t.start()
