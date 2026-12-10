#!/usr/bin/env python3
"""Change only the imported original module's runtime budget, never its file."""
import argparse
import hashlib
import importlib
import json
import math
import sys
import threading
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--budget-hours', type=float, default=24)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('algorithm_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not math.isfinite(args.budget_hours) or args.budget_hours <= 0:
        parser.error('budget-hours must be finite and positive')
    source = args.source.resolve()
    if source.name != 'koopman_symbolic_Sep02.py':
        parser.error('Expected the original koopman_symbolic_Sep02.py')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != args.sha256:
        raise RuntimeError('Original Koopman source checksum differs from the saved experiment')
    sys.path.insert(0, str(source.parent))
    module = importlib.import_module(source.stem)
    if Path(module.__file__).resolve() != source:
        raise RuntimeError('Imported an unexpected Koopman module')
    if module._COMPUTE_RUN_LIMIT_SECONDS != 36000.0:
        raise RuntimeError('Unexpected original runtime budget')
    module._COMPUTE_RUN_LIMIT_SECONDS = args.budget_hours * 3600
    print('[budget] '+json.dumps({'original_seconds': 36000,
          'effective_seconds': module._COMPUTE_RUN_LIMIT_SECONDS,
          'source_sha256': digest, 'source_file_unchanged': True}), flush=True)
    if args.check_only:
        return
    algorithm_args = args.algorithm_args
    if algorithm_args[:1] == ['--']:
        algorithm_args = algorithm_args[1:]
    sys.argv = [str(source), *algorithm_args]
    started = time.monotonic()
    stopped = threading.Event()
    main_thread_id = threading.get_ident()

    def compute_snapshot():
        # Sample names only, never locals/arrays. This does not wrap numerical routines.
        frame = sys._current_frames().get(main_thread_id)
        stack = []
        while frame is not None:
            if Path(frame.f_code.co_filename).resolve() == source and len(stack) < 8:
                stack.append(frame.f_code.co_name)
            frame = frame.f_back
        last = getattr(module, '_COMPUTE_LAST_RAW_REPORT', None) or {}
        selected = {name:last[name] for name in
                    ['mode', 'workers', 'scheduling_reason', 'seconds', 'task_count'] if name in last}
        return {'algorithm_stack': stack,
                'persistent_pool_size': getattr(module, '_COMPUTE_POOL_SIZE', 0),
                'last_completed_dispatch': selected}

    def heartbeat():
        while not stopped.wait(60):
            print('[heartbeat] '+json.dumps({'elapsed_seconds': round(time.monotonic()-started, 1),
                  'parent_cpu_seconds': round(time.process_time(), 1),
                  'budget_seconds': module._COMPUTE_RUN_LIMIT_SECONDS,
                  **compute_snapshot()}, default=str), flush=True)

    threading.Thread(target=heartbeat, daemon=True).start()
    failed = True
    try:
        module._cli_main()
        failed = False
    finally:
        stopped.set()
        module._compute_shutdown_pool(abort=failed)
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Original source changed during the run')


if __name__ == '__main__':
    main()
