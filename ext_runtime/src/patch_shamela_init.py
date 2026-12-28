"""Idempotent Patcher & Rollback Helper for library.zip (shamela__init__.pyc).

Compiles the 4-line shamela_ext.bootstrap hook using Shamela's own embedded
python37.dll so the bytecode magic (420d0d0a) matches 100%, while preserving
library.zip.orig for instant 1-second rollback.
"""
import ctypes
import os
import shutil
import sys
from pathlib import Path


def patch_payload_dir(payload_dir: Path) -> None:
    lib_dir = payload_dir / "lib"
    zip_path = lib_dir / "library.zip"
    orig_path = lib_dir / "library.zip.orig"
    if not zip_path.is_file():
        raise FileNotFoundError(f"library.zip not found at {zip_path}")
    if not orig_path.is_file():
        shutil.copy2(zip_path, orig_path)

    os.chdir(str(payload_dir))
    for k in list(os.environ):
        if k.upper().startswith("PYTHON"):
            del os.environ[k]
    os.environ["PATH"] = str(payload_dir) + os.pathsep + os.environ.get("PATH", "")

    py37 = ctypes.CDLL(str(payload_dir / "python37.dll"))
    ctypes.c_int.in_dll(py37, "Py_NoSiteFlag").value = 1
    py37.Py_SetPath.argtypes = [ctypes.c_wchar_p]
    py37.Py_SetPath(f"{orig_path};{lib_dir}")
    py37.Py_Initialize()
    py37.PyRun_SimpleString.argtypes = [ctypes.c_char_p]

    py_code = f"""
import zipfile, marshal, importlib.util

orig_zip = r'{orig_path}'
dst_zip = r'{zip_path}.tmp'

src = '''import os
import sys
import BUILD_CONSTANTS

sys.frozen = True
DIR_NAME = os.path.dirname(sys.executable)
if hasattr(BUILD_CONSTANTS, "TCL_LIBRARY"):
    os.environ["TCL_LIBRARY"] = os.path.join(DIR_NAME, BUILD_CONSTANTS.TCL_LIBRARY)
if hasattr(BUILD_CONSTANTS, "TK_LIBRARY"):
    os.environ["TK_LIBRARY"] = os.path.join(DIR_NAME, BUILD_CONSTANTS.TK_LIBRARY)
if hasattr(BUILD_CONSTANTS, "PYTZ_TZDATADIR"):
    os.environ["PYTZ_TZDATADIR"] = os.path.join(DIR_NAME, BUILD_CONSTANTS.PYTZ_TZDATADIR)

def run():
    try:
        import shamela_ext.bootstrap as _ext_boot
        _ext_boot.install()
    except Exception:
        import traceback
        traceback.print_exc()
    name = __name__.rpartition("__init__")[0] + "__main__"
    code = __loader__.get_code(name)
    m = __import__("__main__")
    m.__dict__["__file__"] = code.co_filename
    exec(code, m.__dict__)
'''

with zipfile.ZipFile(orig_zip, 'r') as zin:
    orig_pyc = zin.read('shamela__init__.pyc')
    header16 = orig_pyc[:16]
    co = compile(src, 'Console.py', 'exec')
    new_pyc = header16 + marshal.dumps(co)
    with zipfile.ZipFile(dst_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == 'shamela__init__.pyc':
                zout.writestr(item, new_pyc)
            else:
                zout.writestr(item, zin.read(item.filename))
print('PATCHED_OK', len(new_pyc))
""".encode("utf-8")

    rc = py37.PyRun_SimpleString(py_code)
    if rc != 0:
        raise RuntimeError(f"PyRun_SimpleString failed with rc={rc}")
    tmp_zip = Path(str(zip_path) + ".tmp")
    os.replace(str(tmp_zip), str(zip_path))
    print(f"Successfully updated {zip_path} (backup at {orig_path})")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\shamela-sandbox\app\win\64\112")
    patch_payload_dir(target)
