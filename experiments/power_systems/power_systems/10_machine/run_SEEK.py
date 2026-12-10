"""Ten-machine SEEK entry: new runs save and evaluate complete native float64 models."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.run_experiment import dispatch

if __name__ == '__main__':
    if any(arg == '--system' or arg.startswith('--system=') for arg in sys.argv[1:]):
        raise SystemExit('This entry is fixed to 10_machine; use SEEK.py to choose another system')
    sys.argv[1:1] = ['--system', '10_machine']
    dispatch('SEEK')
