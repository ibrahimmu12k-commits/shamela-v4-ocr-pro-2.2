# -*- coding: utf-8 -*-
"""Windows Credential Manager Wrapper & Secret Sanitizer (Python 3.7+ and 3.12 compatible).

Stores MCP authentication tokens and optional OpenAI Secure MCP Tunnel credentials
exclusively in the OS Credential Manager (Advapi32 CredWriteW / CredReadW / CredDeleteW),
never in plaintext config files, CLI arguments, or logs.
"""
from __future__ import print_function

import binascii
import ctypes
from ctypes import wintypes
import os
import re


CRED_TYPE_GENERIC = 1
CRED_PERSIST_LOCAL_MACHINE = 2

TARGET_LOCAL_TOKEN = "ShamelaOriginalMCP:local:bearer_token"
TARGET_TUNNEL_ID = "ShamelaOriginalMCP:openai:tunnel_id"
TARGET_TUNNEL_KEY = "ShamelaOriginalMCP:openai:control_plane_api_key"


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


class _CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", _FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


_PCREDENTIALW = ctypes.POINTER(_CREDENTIALW)
_advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

_CredWriteW = _advapi32.CredWriteW
_CredWriteW.argtypes = [_PCREDENTIALW, wintypes.DWORD]
_CredWriteW.restype = wintypes.BOOL

_CredReadW = _advapi32.CredReadW
_CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_PCREDENTIALW)]
_CredReadW.restype = wintypes.BOOL

_CredDeleteW = _advapi32.CredDeleteW
_CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
_CredDeleteW.restype = wintypes.BOOL

_CredFree = _advapi32.CredFree
_CredFree.argtypes = [ctypes.c_void_p]
_CredFree.restype = None


def set_secret(target_name, secret_value, username="shamela-local-mcp"):
    raw = (secret_value or "").encode("utf-16-le")
    buf = (ctypes.c_ubyte * max(1, len(raw)))()
    for i, b in enumerate(bytearray(raw)):
        buf[i] = b
    cred = _CREDENTIALW()
    cred.Flags = 0
    cred.Type = CRED_TYPE_GENERIC
    cred.TargetName = target_name
    cred.Comment = "Al-Maktaba Al-Shamela Local MCP Credential"
    cred.CredentialBlobSize = len(raw)
    cred.CredentialBlob = ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte))
    cred.Persist = CRED_PERSIST_LOCAL_MACHINE
    cred.AttributeCount = 0
    cred.Attributes = None
    cred.UserName = username
    ok = _CredWriteW(ctypes.byref(cred), 0)
    if not ok:
        err = ctypes.get_last_error()
        raise OSError("تعذر حفظ بيانات الاعتماد في مخزن أسرار Windows (رمز {})".format(err))
    return True


def get_secret(target_name):
    pcred = _PCREDENTIALW()
    ok = _CredReadW(target_name, CRED_TYPE_GENERIC, 0, ctypes.byref(pcred))
    if not ok:
        return None
    try:
        cred = pcred.contents
        size = int(cred.CredentialBlobSize)
        if size <= 0 or not cred.CredentialBlob:
            return ""
        raw = bytes(bytearray(cred.CredentialBlob[i] for i in range(size)))
        return raw.decode("utf-16-le")
    finally:
        _CredFree(pcred)


def delete_secret(target_name):
    _CredDeleteW(target_name, CRED_TYPE_GENERIC, 0)


def ensure_local_bearer_token(rotate=False):
    tok = None if rotate else get_secret(TARGET_LOCAL_TOKEN)
    if tok and len(tok) >= 32:
        return tok
    new_tok = binascii.hexlify(os.urandom(32)).decode("ascii")
    set_secret(TARGET_LOCAL_TOKEN, new_tok)
    return new_tok


_REDACT_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{16,}", re.IGNORECASE),
    re.compile(r"\b[0-9a-fA-F]{64}\b"),
]


def redact_secrets(text):
    out = str(text or "")
    for pat in _REDACT_PATTERNS:
        out = pat.sub("[REDACTED_SECRET]", out)
    return out
