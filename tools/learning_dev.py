"""Run the development-only screen in docs/LEARNING_DEV.md on Linux."""
import argparse
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import time

ARMS = ('cns', 'cns-shuffled', 'mlp-matched')
SEEDS = (2, 3, 4)


def capacity(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    fcntl.flock(lock, fcntl.LOCK_UN)
    available = Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]
    return int(available) >= 3072 * 1024


def command(setting, arm, seed, output):
    if setting in ('clone', 'aggregate'):
        return ['node', 'tools/imitate.mjs', arm, str(seed), str(output), setting]
    args = ['node', 'tools/train.mjs', '--rule', 'hoop-v2', '--validation-only',
            '--brain', arm, '--seed', str(seed), '--opt', 'ppo', '--iters', '320',
            '--episodes', '32', '--minibatch', '256', '--eval-every', '20',
            '--val-seed', '4242', '--val', '100', '--lr', '0.003', '--out', str(output)]
    if arm == 'cns-shuffled':
        args.extend(['--shuffle-seed', str(seed)])
    if setting in ('A1', 'A2'):
        args.append('--require-height')
    if setting == 'A2':
        args.extend(['--curriculum', '160'])
    return args


def screen(setting, directory, lock):
    queue = [(arm, seed, directory / f'{setting}-{seed}-{arm}.json')
             for seed in SEEDS for arm in ARMS]
    active = {}
    paused = False
    rows = []
    try:
        while active or queue:
            stop = not capacity(lock)
            if stop != paused:
                for proc in active:
                    proc.send_signal(signal.SIGSTOP if stop else signal.SIGCONT)
                paused = stop
                print('paused' if paused else 'resuming', flush=True)
            for proc in list(active):
                if proc.poll() is None:
                    continue
                arm, seed, path = active.pop(proc)
                if proc.returncode:
                    raise RuntimeError(f'Failed {path}')
                w = json.loads(path.read_text())
                v = w['validation']
                if (w['kind'] != arm or w['seed'] != seed or w['rule'] != 'hoop-v2'
                        or 'heldOut' in w or v['episodes'] != 100 or v['seed'] != 4242):
                    raise ValueError(f'Invalid development result {path}')
                rows.append(dict(network=arm, seed=seed, validation=v, curve=w['curve']))
                print(setting, arm, seed, v['makes'], flush=True)
            if queue and not stop and len(active) < 5:
                arm, seed, path = queue.pop(0)
                args = command(setting, arm, seed, path)
                with path.with_suffix('.log').open('x') as log:
                    proc = subprocess.Popen(['nice', '-n', '8', *args], stdout=log, stderr=log)
                active[proc] = (arm, seed, path)
            time.sleep(0.15)
    finally:
        for proc in active:
            proc.send_signal(signal.SIGCONT)
            proc.terminate()
            proc.wait()
    rows.sort(key=lambda row: (row['network'], row['seed']))
    (directory / f'{setting}.json').write_text(json.dumps(rows, indent=2) + '\n')
    return all(r['validation']['makes'] >= 80 for r in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--lock', required=True, type=Path)
    parser.add_argument('--method', choices=('A', 'B'), required=True)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    steps = ['A0', 'A1', 'A2'] if args.method == 'A' else ['clone', 'aggregate']
    with args.lock.open('a') as lock:
        for setting in steps:
            if screen(setting, args.directory, lock):
                break


if __name__ == '__main__':
    main()
