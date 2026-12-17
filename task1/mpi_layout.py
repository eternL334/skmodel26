from __future__ import print_function
from array import array
import csv
from glob import glob
import math
import os
import subprocess
import sys

from mpi_control import placement


heights = [500, 550, 600, 650, 700]
layouts = ['native', 'padded', 'shifted']
controls = ['seq', 'mpi', 'seq-profile', 'mpi-profile']
metrics = ['solve_s', 'loop_s', 'stencil_ns', 'update_ns', 'direction_ns',
           'vectors_ns', 'exchange_ns', 'allreduce_ns']
phases = ['stencil_s', 'update_s', 'direction_s', 'exchange_x_s', 'exchange_y_s', 'allreduce_s']


def launch(prefix, mode, m, n, p):
    program = 'build/poisson_'
    cmd = ['mpiexec', '-n', str(p), 'env', 'OMP_NUM_THREADS=1', 'TASK1_SKIP_FIELD=1',
           'TASK1_PIN_CPU=lowest', 'TASK1_PLACEMENT=' + prefix]
    plain = mode in ('seq', 'mpi')
    if plain:
        exe = 'mpi-native' if mode == 'mpi' else mode
        cmd += [os.path.abspath(program + exe), str(m), str(n), '1e-8', prefix]
    else:
        binary = 'mpi-padded' if mode in ('padded', 'shifted') else 'mpi-layout'
        cmd += [os.path.abspath(program + binary), mode.split('-')[0], str(m), str(n), prefix]
    print('Running', os.path.basename(prefix))
    with open(prefix + '.log', 'w') as log:
        subprocess.check_call(cmd, stdout=log)
    if plain:
        with open(prefix + '.log') as log:
            r = dict(pair for pair in (line.split() for line in log) if len(pair) == 2)
        if (int(r['iterations']) != 1736 or int(r['restarts']) or not int(r['converged'])
                or int(r.get('processes', 1)) != 1 or not 0 <= float(r['relative_residual']) < 1e-8
                or not 0 < float(r['seconds']) < float('inf')):
            raise ValueError('Invalid full solve: ' + prefix)
        return [float(r['seconds'])]
    return profile(prefix, mode, m, n, p)


def profile(prefix, mode, m, n, p):
    steps = 100 if p == 4 else 1736
    rows = []
    for rank in range(p):
        with open(prefix + '_rank%d.txt' % rank) as f:
            row = dict(zip(next(f).split(), map(float, next(f).split())))
        if mode in ('padded', 'shifted'):
            step = 128 if mode == 'shifted' else 0
            for i, key in enumerate(('r_mod', 'z_mod', 'ap_mod'), 1):
                if (row[key] - row['b_mod']) % 65536 != i*step:
                    raise ValueError('Wrong array offsets: ' + prefix)
        if (row['rank'] != rank or row['iterations'] != steps or row['converged'] != (p == 1)
                or not 0 < row['loop_s'] <= row['solve_s'] < float('inf')
                or not 0 <= row['residual'] < (1e-8 if p == 1 else float('inf'))
                or any(not 0 <= row[k] < float('inf') for k in phases)
                or sum(row[k] for k in phases) > row['loop_s'] + 1e-8):
            raise ValueError('Invalid profile: ' + prefix)
        rows.append(row)
    count = (m-1)*(n-1)
    if sum(r['nx']*r['ny'] for r in rows) != count:
        raise ValueError('Wrong block sizes: ' + prefix)
    stencil, update, direction, x, y, reduction = [
        sum(r[k] for r in rows)*1e9/(count*steps) for k in phases]
    return [max(r['solve_s'] for r in rows), max(r['loop_s'] for r in rows),
            stencil, update, direction, update+direction, x+y, reduction]


def check_fields(prefixes):
    error = 0
    for rank in range(4):
        fields = {}
        for mode, prefix in prefixes.items():
            name = prefix + '_rank%d.txt' % rank
            with open(name) as f:
                row = dict(zip(next(f).split(), next(f).split()))
            with open(name + '.bin', 'rb') as f:
                w = array('d', f.read())
            if len(w) != int(row['nx'])*int(row['ny']) or not all(math.isfinite(x) for x in w):
                raise ValueError('Invalid field: ' + name)
            fields[mode] = w
            os.remove(name + '.bin')
        for mode in ('padded', 'shifted'):
            if len(fields[mode]) != len(fields['native']):
                raise ValueError('Different block sizes')
            error = max(error, max(abs(x-y) for x, y in zip(fields['native'], fields[mode])))
    if error >= 1e-10:
        raise ValueError('Layout changed solution: %g' % error)
    return error


def previous_mpi32():
    for path in glob('results/mpi-control_*/timings.txt'):
        env = os.path.join(os.path.dirname(path), 'environment.txt')
        try:
            with open(env, 'rb') as f:
                if b'job 1660372' not in f.read().splitlines():
                    continue
            with open(path, 'rb') as f:
                names = f.readline().split()
                for line in f:
                    row = line.split()
                    if row[:5] == [b'mpi', b'800', b'1200', b'32', b'2']:
                        seconds = float(dict(zip(names, row))[b'median_s'])
                        if 0 < seconds < float('inf'):
                            return seconds
        except (IOError, KeyError, ValueError):
            print('Skipping unreadable MPI32 reference:', path)


def summarize(folder, records):
    results = {}
    with open(os.path.join(folder, 'summary.tsv'), 'w') as out:
        print('mode', 'M', 'N', 'P', 'min_s', 'median_s', 'mean_s', 'max_s',
              *metrics[1:], sep='\t', file=out)
        for key in sorted(records, key=lambda k: (k[1], k[2], k[0])):
            runs = records[key]
            if len(runs) != 5:
                raise ValueError('Incomplete series')
            times = sorted(r[0] for r in runs)
            medians = [sorted(col)[2] for col in zip(*runs)][1:]
            if not medians:
                medians = ['-']*(len(metrics)-1)
            values = [times[0], times[2], sum(times)/5, times[-1]] + medians
            results[key] = dict(zip(metrics, [times[2]] + medians))
            print('\t'.join(map(str, list(key) + values)), file=out)
    report = os.path.join(folder, 'comparison.txt')
    with open(report, 'w') as out:
        print('Median vector time, ns per point per iteration (4 ranks, 100 steps)', file=out)
        print('grid          native   padded  shifted  padded/shifted', file=out)
        for n in heights:
            a, b, c = [results[v, 400, n, 4]['vectors_ns'] for v in layouts]
            print('400x%d     %8.3f %8.3f %8.3f %9.3f' % (n, a, b, c, b/c), file=out)
        seq, mpi = [results[v, 800, 1200, 1]['solve_s'] for v in ('seq', 'mpi')]
        print('800x1200, full solve, median without profiling', file=out)
        print('seq %.6f s, MPI1 %.6f s, MPI1/seq %.3f' % (seq, mpi, mpi/seq), file=out)
        ref = previous_mpi32()
        if ref:
            print('Separate job 1660372, MPI32 %.6f s, MPI1/MPI32 %.3f' % (ref, mpi/ref), file=out)
    with open(report) as f:
        print(f.read())


def recover(folder):
    data = os.path.join(folder, 'data')
    expected = {(mode, 400, n, 4) for mode in layouts for n in heights}
    expected.update((mode, 800, 1200, 1) for mode in controls)
    records, seen = {}, set()
    with open(os.path.join(data, 'runs.tsv')) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            key = (row['mode'], int(row['M']), int(row['N']), int(row['P']))
            trial = int(row['run'])
            if key not in expected or not 1 <= trial <= 5 or (key, trial) in seen:
                raise ValueError('Unexpected or duplicate measurement')
            seen.add((key, trial))
            names = metrics[:1] if key[0] in ('seq', 'mpi') else metrics
            values = [float(row[k]) for k in names]
            if values[0] <= 0 or not all(0 <= v < float('inf') for v in values):
                raise ValueError('Invalid timings')
            records.setdefault(key, []).append(values)
    if len(seen) != 5*len(expected):
        raise ValueError('Incomplete series: %d of %d runs' % (len(seen), 5*len(expected)))
    summarize(data, records)
    subprocess.check_call(['tar', '-czf', 'mpi-layout-recovered.tar.gz', '--exclude=*.bin',
                           'environment.txt', 'control.log', 'data'], cwd=folder)
    print('Archive:', os.path.join(folder, 'mpi-layout-recovered.tar.gz'))


def run(folder):
    records, pins = {}, {}

    def case(trial, mode, m, n, p):
        prefix = os.path.join(folder, 'run%d_%s_%dx%d' % (trial+1, mode, m, n))
        values = launch(prefix, mode, m, n, p)
        ranks = placement(prefix, p)
        if len(set(r[0] for r in ranks)) != 1 or pins.setdefault(p, ranks) != ranks:
            raise ValueError('Placement changed: ' + prefix)
        key = (mode, m, n, p)
        records.setdefault(key, []).append(values)
        print('\t'.join(map(str, [trial+1] + list(key) + values + ['-']*(len(metrics)-len(values)))), file=log)
        log.flush()
        return prefix

    with open(os.path.join(folder, 'runs.tsv'), 'w') as log:
        print('run', 'mode', 'M', 'N', 'P', *metrics, sep='\t', file=log)
        for trial in range(5):
            for n in heights[trial:]+heights[:trial]:
                k = (trial+heights.index(n)) % 3
                order = layouts[k:]+layouts[:k]
                if trial % 2:
                    order.reverse()
                files = {mode: case(trial, mode, 400, n, 4) for mode in order}
                print('400x%d max difference %.4g' % (n, check_fields(files)))
            for mode in (controls if trial % 2 == 0 else controls[::-1]):
                case(trial, mode, 800, 1200, 1)
    summarize(folder, records)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--recover':
        recover(sys.argv[2])
    elif len(sys.argv) == 2 and not sys.argv[1].startswith('-'):
        run(sys.argv[1])
    else:
        sys.exit('Usage: mpi_layout.py data-directory | --recover job-directory')
