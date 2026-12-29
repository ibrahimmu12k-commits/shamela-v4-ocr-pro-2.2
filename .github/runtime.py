"""Build a deterministic, additive repair for the frozen x64 Python 3.7 runtime."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import ast
import subprocess

LIB = 'app/win/64/112/lib/'
REPAIR = 'Shamela-Startup-Fix-x64.zip'


def bindings():
    files = {}
    lock = Path(__file__).with_name('wheels.lock')
    for line in lock.read_text().splitlines():
        digest, url = line.split()
        path = Path(url.split('/')[-1])
        if not path.is_file():
            subprocess.run(['curl', '-fsSL', '--retry', '3', '-o', str(path), url], check=True)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected hash for {path}')
        with ZipFile(path) as wheel:
            for name in wheel.namelist():
                base = Path(name).name
                if name.count('/') == 1 and name.endswith('.py') and base != '__main__.py':
                    data = wheel.read(name)
                    ast.parse(data, name, feature_version=(3, 7))
                    files[LIB + name] = data
                elif '.dist-info/' in name and base.startswith(('LICENSE', 'NOTICE', 'COPYING', 'AUTHORS')):
                    files[LIB + 'licenses/' + name] = wheel.read(name)

    for name in ('jpype/types.py', 'PySide2/__init__.py', 'shiboken2/__init__.py',
                 'fitz/fitz.py', 'certifi/core.py'):
        if LIB + name not in files:
            raise ValueError('Incomplete binding: ' + name)
    return files


if __name__ == '__main__':
    files = bindings()
    with ZipFile(REPAIR, 'w') as out:
        for name, data in sorted(files.items()):
            out.writestr(ZipInfo(name, (2026, 10, 23, 0, 0, 0)), data, ZIP_DEFLATED, 6)
    print(REPAIR, len(files), sha256(Path(REPAIR).read_bytes()).hexdigest())
