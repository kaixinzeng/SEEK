"""Explicitly refresh release hashes after an intentional source change."""
from pathlib import Path
import csv
import hashlib
import json
import unicodedata
from validate_delivery import ROOT, MANIFEST, static_file


def main():
    engine_table = ROOT / 'docs/provenance/ENGINE_VERSIONS.csv'
    with engine_table.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        data = (ROOT / row['path']).read_bytes()
        row.update(sha256=hashlib.sha256(data).hexdigest(), bytes=str(len(data)))
    with engine_table.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['path', 'sha256', 'bytes'])
        writer.writeheader()
        writer.writerows(rows)
    entries = {}
    for path in sorted(ROOT.rglob('*')):
        if not static_file(path):
            continue
        name = unicodedata.normalize('NFC', path.relative_to(ROOT).as_posix())
        if name in entries:
            raise RuntimeError('Unicode-normalized path collision: ' + name)
        entries[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (ROOT / MANIFEST).write_text(json.dumps(entries, indent=2, ensure_ascii=False) + '\n')
    print('Updated hashes for', len(entries), 'files. Run validate_delivery.py next.')


if __name__ == '__main__':
    main()
