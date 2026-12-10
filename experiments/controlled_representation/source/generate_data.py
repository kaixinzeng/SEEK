"""Regenerate the fixed cubic input arrays; the reference flow only creates data."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    if a.output_dir.exists():
        p.error('Choose a fresh output directory.')
    a.output_dir.mkdir(parents=True)
    report = {}
    for name, seed, count in [('cubic_traj30_N15_dt0p1.npy', 3407, 30),
                              ('cubic_test_traj6_N15_dt0p1.npy', 3408, 6)]:
        rng = np.random.default_rng(seed)
        x0 = np.r_[-rng.uniform(.2, 1.2, count//2), rng.uniform(.2, 1.2, count//2)]
        x, t = x0[:, None], (np.arange(15) * .1)[None, :]
        data = (x / np.sqrt(1 + 2*t*x*x))[..., None]
        path = a.output_dir / name
        np.save(path, data, allow_pickle=False)
        original = Path(__file__).resolve().parents[1] / 'data' / name
        np.testing.assert_array_equal(np.load(original, allow_pickle=False), data)
        report[name] = dict(seed=seed, shape=list(data.shape),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            identical_to_archive=path.read_bytes() == original.read_bytes())
    (a.output_dir / 'data_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
