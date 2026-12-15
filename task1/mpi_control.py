from __future__ import print_function
from collections import Counter
import os
import subprocess
import sys


def placement(prefix, p):
    ranks = []
    for rank in range(p):
        path = prefix + '_rank%d_placement.txt' % rank
        with open(path) as f:
            next(f)
            host, r, thread, cpu, allowed, socket, core = next(f).split()
        if int(r) != rank or thread != '0' or cpu != allowed or min(int(core), int(socket)) < 0:
            raise ValueError('Expected one fixed CPU in ' + path)
        ranks.append((host, int(socket), int(core), int(cpu)))
    if len(set(row[:3] for row in ranks)) != p:
        raise ValueError('Multiple ranks on the same core: ' + prefix)
    return ranks


def solve(prefix, binary, m, n, p, flags):
    cmd = ['mpiexec', '-n', str(p)] + flags + [
        'env', 'OMP_NUM_THREADS=1', 'TASK1_PIN_CPU=lowest', 'TASK1_PLACEMENT=' + prefix]
    if m != 80 or binary != 'mpi':
        cmd.append('TASK1_SKIP_FIELD=1')
    cmd += [os.path.abspath('build/poisson_' + binary), str(m), str(n), '1e-8', prefix]
    with open(prefix + '_summary.txt', 'w') as f:
        subprocess.check_call(cmd, stdout=f)
    with open(prefix + '_summary.txt') as f:
        info = dict(line.split(None, 1) for line in f if line.strip())
    seconds = float(info['seconds'])
    if ((int(info['M']), int(info['N'])) != (m, n) or
            int(info['converged']) != 1 or int(info['restarts']) != 0 or
            int(info['iterations']) != {80: 151, 400: 892, 800: 1736}[m] or
            int(info.get('processes', 1)) != p or int(info.get('threads_max', 1)) != 1 or
            not 0 <= float(info['step_norm']) < 1e-8 or
            not 0 <= float(info['relative_residual']) < 1e-8 or
            not 0 < seconds < float('inf')):
        raise ValueError('Unexpected solver result: ' + prefix)
    return seconds, placement(prefix, p)


def probe(folder):
    _, all_ranks = solve(os.path.join(folder, 'probe32'), 'mpi', 80, 80, 32, [])
    hosts = Counter(row[0] for row in all_ranks)
    if sorted(hosts.values()) != [16, 16]:
        raise ValueError('Expected two nodes with 16 ranks each: %s' % hosts)
    first = all_ranks[0][0]
    second = next(host for host in hosts if host != first)
    if [row[0] for row in all_ranks] != [first]*16 + [second]*16:
        raise ValueError('Expected consecutive ranks on each node')
    expected = all_ranks[:8] + all_ranks[16:24]
    options = [['--map-by', 'ppr:8:node'], ['--host', first + ':8,' + second + ':8'],
               ['--map-by', 'node', '--rank-by', 'slot']]
    for i, flags in enumerate(options):
        try:
            _, ranks = solve(os.path.join(folder, 'probe16_%d' % i), 'mpi', 80, 80, 16, flags)
            if ranks == expected:
                print('Verified 8+8:', ' '.join(flags))
                return all_ranks, expected, flags
        except (subprocess.CalledProcessError, ValueError, IOError, KeyError) as error:
            print('Mapping probe failed:', flags, error)
    raise ValueError('Cannot reproduce the first eight cores on both nodes')


def configurations():
    cases = [('seq', 400, 600, 1, 1), ('seq', 800, 1200, 1, 1)]
    for p in (1, 2, 4):
        cases.append(('mpi', 80, 80, p, 1))
    cases += [('mpi', 400, 600, 16, 1), ('mpi', 800, 1200, 4, 1)]
    for m, n, p, nodes in [(400, 600, 2, 1), (400, 600, 4, 1), (400, 600, 8, 1),
                           (800, 1200, 8, 1), (800, 1200, 16, 1), (800, 1200, 16, 2),
                           (800, 1200, 32, 2)]:
        for binary in ('mpi-old', 'mpi', 'mpi-old-profile', 'mpi-profile'):
            cases.append((binary, m, n, p, nodes))
    return cases


def run(folder):
    full, split, split_flags = probe(folder)
    with open(os.path.join(folder, 'environment.txt'), 'a') as f:
        print('8+8 flags', ' '.join(split_flags), file=f)
        print('old MPI solver 81930848', file=f)
    cases = configurations()
    times = {case: [] for case in cases}
    with open(os.path.join(folder, 'placement.txt'), 'w') as log:
        log.write('run version M N P nodes rank host socket core cpu\n')
        for trial in range(1, 6):
            dest = os.path.join(folder, 'run%d' % trial)
            os.mkdir(dest)
            order = cases[trial-1:] + cases[:trial-1]
            if trial % 2 == 0:
                order.reverse()
            for case in order:
                binary, m, n, p, nodes = case
                name = '%dx%d_%s_p%d_n%d' % (m, n, binary, p, nodes)
                print('Run', trial, name)
                spread = p == 16 and nodes == 2
                seconds, ranks = solve(os.path.join(dest, name), binary, m, n, p,
                                       split_flags if spread else [])
                if ranks != (split if spread else full[:p]):
                    raise ValueError('Placement changed: run%d/%s' % (trial, name))
                for rank, row in enumerate(ranks):
                    print(trial, binary, m, n, p, nodes, rank, *row, file=log)
                times[case].append(seconds)

    with open(os.path.join(folder, 'timings.txt'), 'w') as f:
        print('version M N P nodes min_s median_s mean_s max_s speedup_vs_seq', file=f)
        for case in cases:
            binary, m, n, p, nodes = case
            values = sorted(times[case])
            speedup = '-'
            if m != 80 and not binary.endswith('-profile'):
                base = sorted(times['seq', m, n, 1, 1])[2]
                speedup = '%.4f' % (base/values[2])
            print(binary, m, n, p, nodes, values[0], values[2], sum(values)/5,
                  values[4], speedup, file=f)


if __name__ == '__main__':
    run(sys.argv[1])
