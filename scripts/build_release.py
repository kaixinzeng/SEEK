"""Create a portable ZIP without macOS metadata, bytecode or local caches."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import zipfile
import subprocess
import sys
import tempfile
import unicodedata

ROOT=Path(__file__).resolve().parents[1]
EXCLUDED={'.git', '.runtime', '.pytest_cache', '.ruff_cache', '.DS_Store','__MACOSX','__pycache__','.vscode','.venv','.envs','.mplcache','.cache','outputs','new_runs'}


def include(path):
    if path == ROOT/'outputs/OUTPUTS.md':return True
    return path.is_file() and not any(x in EXCLUDED or x.startswith('._') for x in path.relative_to(ROOT).parts) and path.suffix not in ['.pyc','.pyo']


def release_name(root):
    metadata = json.loads((root / 'RELEASE.json').read_text(encoding='utf-8'))
    name = metadata.get('release')
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
        raise ValueError('RELEASE.json release must be a single portable directory name.')
    return name


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();dest=a.output.resolve()
    if dest.exists():p.error('Choose a fresh ZIP path; originals are protected.')
    if dest.is_relative_to(ROOT):p.error('Place the ZIP outside SEEK to avoid self-inclusion.')
    try:
        release = release_name(ROOT)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    with tempfile.TemporaryDirectory(prefix='seek_release_') as temp:
        subprocess.run([sys.executable, '-B', str(ROOT/'scripts/validate_delivery.py'), '--output', str(Path(temp)/'check.json')], check=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    files=sorted(q for q in ROOT.rglob('*') if include(q))
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,strict_timestamps=False) as z:
        for q in files:z.write(q,Path(release)/unicodedata.normalize('NFC', q.relative_to(ROOT).as_posix()))
    with zipfile.ZipFile(dest) as z:
        bad=z.testzip()
        if bad:raise RuntimeError('ZIP CRC check failed: '+bad)
    digest=hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix('.zip.sha256').write_text(digest+'  '+dest.name+'\n')
    print(json.dumps(dict(zip=str(dest),release=release,files=len(files),bytes=dest.stat().st_size,sha256=digest,zip_crc_check='passed'),indent=2))


if __name__=='__main__':main()
