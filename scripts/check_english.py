"""Check release text and filenames for CJK characters and enforce one project README."""
from pathlib import Path
import argparse
import json
import re

ROOT = Path(__file__).resolve().parents[1]
CJK = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]')
THIRD_PARTY_READMES = {
    'experiments/hspc/third_party/scDiffEq/README.md',
    'experiments/hspc/third_party/scDiffEq/src/scdiffeq/core/lightning_models/README.md',
    'experiments/mdbench/reproduction/source/README.md',
    'experiments/mdbench/reproduction/source/scripts/README.md',
    'experiments/mdbench/reproduction/source/mdbench/algorithms/sr/e2e/symbolicregression/README.md',
    'experiments/mdbench/reproduction/source/mdbench/algorithms/sr/dso/dso/README.md',
}
EXCLUDED = {'.git', '.runtime', '__pycache__', '.venv', '.envs', '.mplcache', '.cache',
            'outputs', 'new_runs', '.DS_Store', '.pytest_cache', '.ruff_cache'}


def audit(files=None):
    if files is None:
        files = [p for p in ROOT.rglob('*') if p.is_file()
                 and not any(x in EXCLUDED or x.startswith('._') for x in p.relative_to(ROOT).parts)]
        placeholder = ROOT / 'outputs/OUTPUTS.md'
        if placeholder.exists():
            files.append(placeholder)
    errors, readmes, text_count = [], [], 0
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        if CJK.search(relative):
            errors.append('CJK filename: ' + relative)
        if 'readme' in path.name.lower():
            readmes.append(relative)
        try:
            value = path.read_text(encoding='utf-8-sig')
        except UnicodeDecodeError:
            continue
        text_count += 1
        match = CJK.search(value)
        if not match and path.suffix in {'.json', '.jsonl', '.ipynb'} and '\\u' in value:
            decoded = re.sub(r'\\u([0-9a-fA-F]{4})', lambda m: chr(int(m[1], 16)), value)
            match = CJK.search(decoded)
            if match:
                errors.append('CJK Unicode escape: ' + relative)
                continue
        if match:
            line = value.count('\n', 0, match.start()) + 1
            errors.append(f'CJK text: {relative}:{line}')
    project_readmes = sorted(set(readmes) - THIRD_PARTY_READMES)
    if project_readmes != ['README.md']:
        errors.append('Expected exactly one project README: ' + repr(project_readmes))
    missing = THIRD_PARTY_READMES - set(readmes)
    if missing:
        errors.append('Missing original dependency README files: ' + repr(sorted(missing)))
    return dict(passed=not errors, text_files_scanned=text_count, project_readmes=project_readmes,
                third_party_readmes=len(set(readmes) & THIRD_PARTY_READMES), errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error('Choose a fresh report path.')
    result = audit()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
