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


def solve(prefix, binary, m, n, p, hosts=None, split=False):
    cmd = ['mpiexec', '-n', str(32 if split else p)]
    if hosts:
        cmd += ['--host', hosts]
    cmd += ['env', 'OMP_NUM_THREADS=1', 'TASK1_PIN_CPU=lowest', 'TASK1_PLACEMENT=' + prefix]
    if split:
        cmd.append('TASK1_SPLIT_8_8=1')
    if m != 80 or binary != 'mpi':
        cmd.append('TASK1_SKIP_FIELD=1')
    exe = {'mpi': 'mpi-native', 'mpi-profile': 'mpi-native-profile'}.get(binary, binary)
    cmd += [os.path.abspath('build/poisson_' + exe), str(m), str(n), '1e-8', prefix]
    with open(prefix + '_summary.txt', 'w') as f:
        subprocess.check_call(cmd, stdout=f)
    with open(prefix + '_summary.txt') as f:
        fields = [line.split() for line in f]
        info = dict(row for row in fields if len(row) == 2)
    if 'seconds' not in info:
        raise ValueError('No solver time in ' + prefix + '_summary.txt')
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
    _, all_ranks = solve(os.path.join(folder, 'probe32'), 'mpi', 80, 80, 32)
    hosts = Counter(row[0] for row in all_ranks)
    if sorted(hosts.values()) != [16, 16]:
        raise ValueError('Expected two nodes with 16 ranks each: %s' % hosts)
    first = all_ranks[0][0]
    second = next(host for host in hosts if host != first)
    if [row[0] for row in all_ranks] != [first]*16 + [second]*16:
        raise ValueError('Expected consecutive ranks on each node')
    expected_hosts = [first]*8 + [second]*8
    direct = {'hosts': ','.join(expected_hosts)}
    try:
        _, ranks = solve(os.path.join(folder, 'probe16_hosts'), 'mpi', 80, 80, 16, **direct)
        if [row[0] for row in ranks] == expected_hosts and set(ranks) <= set(all_ranks):
            print('Verified 8+8 with 16 launched ranks')
            return all_ranks, ranks, direct
        print('Direct placement:', ranks)
    except (subprocess.CalledProcessError, ValueError, IOError, KeyError, StopIteration) as error:
        print('Direct placement failed:', error)

    _, ranks = solve(os.path.join(folder, 'probe16_split'), 'mpi', 80, 80, 16, split=True)
    if ranks != all_ranks[:8] + all_ranks[16:24]:
        raise ValueError('Unexpected placement after MPI_Comm_split: %s' % ranks)
    print('Verified 8+8 with 16 active ranks out of 32')
    return all_ranks, ranks, {'split': True}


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
    full, split, options = probe(folder)
    with open(os.path.join(folder, 'environment.txt'), 'a') as f:
        print('8+8 placement', options.get('hosts', 'MPI_Comm_split 0-7,16-23 of 32'), file=f)
        print('old MPI solver 81930848', file=f)
    layouts = {(32, 2): full, (16, 2): split}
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
                launch = options if (p, nodes) == (16, 2) else {}
                seconds, ranks = solve(os.path.join(dest, name), binary, m, n, p, **launch)
                if nodes == 1 and any(row[0] != full[0][0] for row in ranks):
                    raise ValueError('Expected first host only: ' + name)
                expected = layouts.setdefault((p, nodes), ranks)
                if ranks != expected:
                    raise ValueError('Placement changed: run%d/%s, expected %s, got %s' %
                                     (trial, name, expected, ranks))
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
