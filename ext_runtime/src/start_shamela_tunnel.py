"""Launch or validate the official OpenAI Secure MCP Tunnel for Al-Maktaba Al-Shamela.

Reads Tunnel ID and restricted Runtime API Key strictly from Windows Credential Manager
(zero plaintext secrets on disk or CLI arguments).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
HOME_DIR = SRC_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mcp_cred_store as cs


def _clean_env(tkey: str, tid: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith("PYTHON") and k.upper() not in ("TCL_LIBRARY", "TK_LIBRARY")
    }
    env["CONTROL_PLANE_API_KEY"] = tkey
    env["CONTROL_PLANE_TUNNEL_ID"] = tid
    env["PYTHONUTF8"] = "1"
    return env


def build_cmd(mode: str, health_url_file: str | None = None) -> tuple[list[str], dict[str, str]]:
    tid = (cs.get_secret(cs.TARGET_TUNNEL_ID) or "").strip()
    tkey = (cs.get_secret(cs.TARGET_TUNNEL_KEY) or "").strip()
    if not tid or not tkey:
        raise RuntimeError("بيانات النفق غير محفوظة في Windows Credential Manager.")

    t_exe = str(HOME_DIR / "ext_runtime" / "bin" / "tunnel-client.exe")
    py_exe = (HOME_DIR / "ext_runtime" / "python" / "python.exe").as_posix()
    srv_py = (HOME_DIR / "ext_runtime" / "src" / "shamela_mcp_server.py").as_posix()
    home_posix = HOME_DIR.as_posix()
    stdio_cmd = subprocess.list2cmdline([py_exe, "-B", srv_py, "--shamela-home", home_posix, "--transport", "stdio"])

    cmd = [
        t_exe,
        mode,
        "--control-plane.tunnel-id", tid,
        "--control-plane.api-key", "env:CONTROL_PLANE_API_KEY",
        "--mcp.command", stdio_cmd,
        "--health.listen-addr", "127.0.0.1:0",
    ]
    if mode == "run":
        cmd.extend(["--mcp.stdio-failure-policy", "restart"])
    if health_url_file:
        cmd.extend(["--health.url-file", health_url_file])
    return cmd, _clean_env(tkey, tid)


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "doctor"
    health_file = sys.argv[2] if len(sys.argv) > 2 else None
    cmd, env = build_cmd(mode, health_url_file=health_file)
    if mode == "doctor":
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(r.stdout)
        if r.stderr:
            print(r.stderr)
        return r.returncode
    # Run foreground daemon (used when started as daemon process)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
