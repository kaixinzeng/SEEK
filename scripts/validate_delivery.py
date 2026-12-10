"""Check package files, hashes, syntax, English text and documented entry points."""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import shlex
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'docs/provenance/MANIFEST.sha256.json'
EXCLUDED = {'.git', '.runtime', '.pytest_cache', '.ruff_cache', '.DS_Store', '__MACOSX', '__pycache__', '.vscode', '.venv', '.envs', '.mplcache', '.cache', 'outputs', 'new_runs'}


def static_file(path):
    if path == ROOT / 'outputs/OUTPUTS.md':
        return True
    return (path.is_file() and path.relative_to(ROOT).as_posix() != MANIFEST
            and not any(x in EXCLUDED or x.startswith('._') for x in path.relative_to(ROOT).parts)
            and path.suffix not in {'.pyc', '.pyo'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new report path.')
    errors, checks = [], {}
    required = ['README.md', 'LICENSE', 'demo.py', 'requirements.txt', 'requirements-replay.txt',
                'scripts/train.py', 'scripts/reproduce.py', 'scripts/build_paper_figures.py',
                'scripts/validate_paper.py', 'docs/REPRODUCING.md', 'RELEASE.json', 'CITATION.cff',
                'scripts/figures/assets/ASSET_PROVENANCE.json', 'docs/PAPER_INDEX.csv', 'docs/THIRD_PARTY.md',
                'docs/provenance/ENGINE_VERSIONS.csv', 'docs/validation/VERIFICATION.json',
                'docs/provenance/SOURCE_FILES.json',
                'experiments/canonical_systems/docs/PROTOCOL.md',
                'experiments/controlled_representation/docs/PROTOCOL.md',
                'experiments/real_systems/docs/PROTOCOL.md',
                'experiments/power_systems/docs/protocol.md',
                'experiments/mdbench/docs/MDBENCH_REPRODUCTION.md',
                'experiments/hspc/docs/HSPC_REPRODUCTION.md',
                'experiments/ablation_sensitivity/docs/PROTOCOL.md',
                'experiments/controlled_representation/run.py',
                'experiments/controlled_representation/reproduce.py',
                'experiments/controlled_representation/configs/fixed_basis.json',
                'experiments/controlled_representation/configs/feedback_selection.json', MANIFEST]
    for name in required:
        if not (ROOT / name).is_file():
            errors.append('missing ' + name)
    files = sorted(p for p in ROOT.rglob('*') if static_file(p))
    from check_english import audit as english_audit
    language = english_audit(files + [ROOT / MANIFEST])
    checks['english_release'] = language
    errors.extend(language['errors'])
    pyfiles = [p for p in files if p.suffix == '.py' and not {'third_party', 'vendor'} & set(p.parts)]
    for path in pyfiles:
        try:
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path.relative_to(ROOT)))
        except Exception as exc:
            errors.append(f'{path.relative_to(ROOT)}: {exc}')
    checks['python_syntax_files'] = len(pyfiles)

    def read_csv(name):
        with (ROOT / name).open(encoding='utf-8-sig', newline='') as handle:
            return list(csv.DictReader(handle))

    try:
        reference = json.loads((ROOT / 'RELEASE.json').read_text())
        if reference['name'] != 'SEEK' or reference['version'] != '1.0.0':
            errors.append('Release metadata are invalid')
        assets = json.loads((ROOT / 'scripts/figures/assets/ASSET_PROVENANCE.json').read_text())
        for asset in assets['assets']:
            path = ROOT / 'scripts/figures/assets' / asset['asset']
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != asset['sha256']:
                errors.append('illustration asset hash differs: ' + asset['asset'])
        checks['main_reference'] = {'version': reference['version'],
                                    'illustration_assets': len(assets['assets']),
                                    'executed_replay_validation': 'Run scripts/validate_paper.py; this check alone does not execute replay.'}
        engines = read_csv('docs/provenance/ENGINE_VERSIONS.csv')
        for row in engines:
            path = ROOT / row['path']
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                errors.append('engine hash differs: ' + row['path'])
        checks['engine_hashes'] = len(engines)
        imported = json.loads((ROOT / 'docs/provenance/SOURCE_FILES.json').read_text())
        for row in imported['files']:
            path = ROOT / row['path']
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                errors.append('source hash differs: ' + row['path'])
        checks['fixed_source_files'] = len(imported['files'])
        entries = json.loads((ROOT / MANIFEST).read_text())
        current_paths = {}
        for p in files:
            name = unicodedata.normalize('NFC', p.relative_to(ROOT).as_posix())
            if name in current_paths:
                errors.append('Unicode-normalized path collision: ' + name)
            current_paths[name] = p
        current = set(current_paths)
        normalized = {unicodedata.normalize('NFC', k): v for k, v in entries.items()}
        if len(normalized) != len(entries):
            errors.append('Unicode-normalized manifest collision')
        entries = normalized
        for name in sorted(current ^ set(entries)):
            errors.append('manifest coverage differs: ' + name)
        for name, digest in entries.items():
            path = current_paths.get(name, ROOT / name)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                errors.append('manifest mismatch: ' + name)
        checks['manifest_files'] = len(entries)
        index = read_csv('docs/PAPER_INDEX.csv')
        for row in index:
            command = shlex.split(row['command_from_root'])
            if command and command[0] == 'python' and not (ROOT / command[1]).is_file():
                errors.append('paper entry missing: ' + command[1])
        checks['paper_index_entries'] = len(index)
        tasks = read_csv('docs/configs/canonical_seek_tasks.csv')
        identities = {(r['system'], r['dt'], r['seed']) for r in tasks}
        if len(tasks) != 870 or len(identities) != 870:
            errors.append('canonical task matrix must have 870 distinct tasks')
        for task in tasks:
            for key in ['input', 'archive_model']:
                if not (ROOT / task[key]).is_file():
                    errors.append('canonical task path missing: ' + task[key])
        checks['canonical_seek_tasks'] = len(tasks)
    except (OSError, ValueError, KeyError) as exc:
        errors.append(str(exc))
    status = dict(integrity_passed=not errors,
                  checks=checks, errors=errors,
                  new_training_executed=False, clean_environment_install_tested=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(status, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(integrity_passed=not errors,
                         errors=len(errors), report=str(args.output)), indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
