"""Run one stage of docs/CONFIRMATION_PROTOCOL.md. No evaluation code."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time
from zoneinfo import ZoneInfo

from learning_dev import ARMS
from second_screen import BUDGET, commands, execute

SEEDS = range(41, 51)
DEADLINE = datetime(2026, 12, 27, 9, tzinfo=ZoneInfo('Europe/London')).timestamp()


def expire(*_):
    raise TimeoutError('Secondary stage deadline')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--method', choices=['C', 'D'], required=True)
    args = parser.parse_args()
    d, method = args.directory, args.method
    if os.nice(0) < 19:
        os.nice(19 - os.nice(0))
    if any(k.startswith('FLY_') for k in os.environ):
        raise RuntimeError('Remove FLY_ overrides')
    if method == 'C':
        d.mkdir(parents=True)
    elif not (d / 'C.complete').exists() or (d / 'D.omitted').exists():
        raise RuntimeError('C required before D, and no prior omission')
    cells = [(method, s, a) for s in SEEDS for a in ARMS[:2]]
    cells.extend((method, s, ARMS[2]) for s in SEEDS)
    tasks = [list(commands(d, cell, BUDGET)) for cell in cells]
    try:
        if method == 'D':
            signal.signal(signal.SIGALRM, expire)
            if time.time() >= DEADLINE:
                expire()
            signal.setitimer(signal.ITIMER_REAL, DEADLINE-time.time())
        with args.lock.open('a') as lock:
            execute(tasks, lock)
        signal.setitimer(signal.ITIMER_REAL, 0)
    except TimeoutError:
        (d / 'D.omitted').write_text('Incomplete at deadline. Exclude all D.\n')
        return
    for cell, task in zip(cells, tasks):
        w = json.loads(task[-1][0].read_text())
        if (w['seed'] != cell[1] or w['kind'] != cell[2] or w['rule'] != 'hoop-v2'
                or w['episodesRun'] != 51200 or w['validation']['seed'] != 4242
                or 'heldOut' in w or len(w['curve']) != 80):
            raise ValueError(cell)
    (d / (method + '.complete')).write_text(str(time.time())+'\n')
    print(method, 'complete', len(cells))


if __name__ == '__main__':
    main()
