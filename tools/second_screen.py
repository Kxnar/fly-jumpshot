"""Run only the predeclared development cells in docs/ROUND_TWO.md."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from zoneinfo import ZoneInfo

from learning_dev import ARMS, capacity, command

SEEDS = (5, 6, 7)
BUDGET = 1600


def commands(directory, cell, iters):
    method, seed, arm = cell
    out = directory / f'{method}-{seed}-{arm}.json'
    args = command('A0', arm, seed, out)
    args[args.index('--iters') + 1] = str(iters)
    if method == 'D':
        start = directory / f'B1-{seed}-{arm}.json'
        yield start, ['node', 'tools/imitate.mjs', arm, str(seed), str(start), 'aggregate', '51200']
        args.extend(['--solver-start', str(start)])
    yield out, args


def execute(tasks, lock):
    pending = list(tasks)
    active = {}
    paused = False
    try:
        while pending or active:
            stop = not capacity(lock)
            if stop != paused:
                for proc in active:
                    proc.send_signal(signal.SIGSTOP if stop else signal.SIGCONT)
                paused = stop
                print('paused' if stop else 'resuming', flush=True)
            for proc in list(active):
                if proc.poll() is None:
                    continue
                path, rest = active.pop(proc)
                if proc.returncode or not path.is_file():
                    raise RuntimeError(f'Failed {path}')
                if rest:
                    pending.insert(0, rest)
            while pending and not stop and len(active) < 6:
                (path, args), *rest = pending.pop(0)
                if path.exists():
                    raise FileExistsError(path)
                with path.with_suffix('.log').open('x') as log:
                    proc = subprocess.Popen(args, stdout=log, stderr=log)
                active[proc] = path, rest
            time.sleep(0.25)
    finally:
        for proc in active:
            proc.send_signal(signal.SIGCONT)
            proc.terminate()
            proc.wait()


def summarize(directory, cells, iters):
    rows = []
    for method, seed, arm in cells:
        path = directory / f'{method}-{seed}-{arm}.json'
        w = json.loads(path.read_text())
        v = w['validation']
        if (w['kind'] != arm or w['seed'] != seed or w['rule'] != 'hoop-v2'
                or w['episodesRun'] != iters*32 or len(w['curve']) != iters//20
                or 'heldOut' in w or v['seed'] != 4242 or v['episodes'] != 100
                or (method == 'D') != ('solverStart' in w)
                or (arm == 'cns-shuffled' and w['shuffle']['seed'] != seed)
                or v['makes'] < max(p['makes'] for p in w['curve'])):
            raise ValueError(path)
        rows.append(dict(method=method, seed=seed, arm=arm, validation=v,
                         solverStart=w.get('solverStart'), curve=[p['makes'] for p in w['curve']]))
    (directory / 'summary.json').write_text(json.dumps(rows, indent=2)+'\n')
    for method in ('C', 'D'):
        for arm in ARMS:
            scores = [r['validation']['makes'] for r in rows if r['arm'] == arm and r['method'] == method]
            print(method, arm, scores, sum(n >= 80 for n in scores), round(sum(scores)/len(scores), 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--lock', required=True, type=Path)
    parser.add_argument('--deadline', required=True, help='UK calendar date, YYYY-MM-DD')
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.deadline+'T08:30').replace(tzinfo=ZoneInfo('Europe/London')).timestamp()
    if os.nice(0) < 19:
        os.nice(19 - os.nice(0))
    if any(k.startswith('FLY_') for k in os.environ):
        raise RuntimeError('Remove FLY_ overrides')
    directory = args.directory
    directory.mkdir(parents=True)
    # Schedule heavy networks first. Each D chain occupies one worker slot.
    cells = [(m, s, a) for a in ARMS for s in SEEDS for m in ('C', 'D')]
    with args.lock.open('a') as lock:
        while not capacity(lock):
            time.sleep(1)
        start = time.monotonic()
        execute([list(commands(directory, cells[0], BUDGET))], lock)
        elapsed = time.monotonic() - start
        remaining = deadline - time.time() - 900
        iters = min(BUDGET, int(BUDGET * remaining / (6 * elapsed) / 20) * 20)
        timing = dict(seconds=elapsed, remainingAfterReserve=remaining, iters=iters, nice=os.nice(0))
        print(timing, flush=True)
        (directory/'timing.json').write_text(json.dumps(timing)+'\n')
        if iters < 20:
            raise RuntimeError('Time budget exhausted')
        if iters != BUDGET:
            for file in directory.glob('C-5-cns.*'):
                file.rename(directory/('calibration-'+file.name))
        queue = cells[1:] if iters == BUDGET else cells
        execute([list(commands(directory, cell, iters)) for cell in queue], lock)
    summarize(directory, cells, iters)


if __name__ == '__main__':
    main()
