from __future__ import print_function
import os
import subprocess
import sys
import time


groups = {
    'cpu': [('seq', 1, 1), ('omp', 1, 20)],
    'mpi': [('mpi', 20, 1), ('hybrid', 20, 8)],
    'gpu1': [('gpu1', 1, 1)],
    'gpu2': [('gpu2', 2, 1)]
}
grids = [(80, 80, 0), (400, 600, 0), (800, 1200, 0),
         (1600, 2400, 20), (3200, 4800, 20), (11520, 17280, 20)]
timers = 'total init grid solve cleanup finalize'.split()
phases = ('grid_kernel setup loop check initial stencil update rollback direction residual reduction '
          'pack exchange allreduce h2d d2h input_copy output_copy halo_upload halo_download sums_copy').split()


def read_rank(path):
    with open(path) as f:
        return dict(line.split() for line in f if line.strip())


def check_binding(prefix, rows, threads, gpu):
    hosts, cores, devices = set(), set(), set()
    for rank, row in enumerate(rows):
        if (int(row['threads']) != threads or int(row['processes']) != len(rows)
                or int(row['rank']) != rank):
            raise ValueError('Wrong rank or thread count: ' + prefix)
        hosts.add(row['host'])
        if gpu:
            if row['device'] == '-' or not 0 < int(row['allocated_bytes']) <= int(row['free_bytes']):
                raise ValueError('Invalid GPU or allocation: ' + prefix)
            devices.add(row['device'])
        with open(prefix + '_rank%d_placement.txt' % rank) as f:
            next(f)
            lines = [line.split() for line in f]
        if len(lines) != threads:
            raise ValueError('Missing thread placement: ' + prefix)
        rank_cores = set()
        rank_cpus = []
        for i, line in enumerate(lines):
            host, r, tid, cpu, mask = line[:5]
            if (host != row['host'] or int(r) != rank or int(tid) != i
                    or cpu != mask):
                raise ValueError('Invalid CPU binding: ' + str(line))
            rank_cpus.append(int(cpu))
            base = '/sys/devices/system/cpu/cpu%s/topology/' % cpu
            with open(base + 'physical_package_id') as f:
                socket = int(f.read())
            with open(base + 'core_id') as f:
                core = int(f.read())
            rank_cores.add((socket, core))
        expected = 1 if len(rows) > 1 else threads
        if len(rank_cores) != expected or rank_cores.intersection(cores):
            raise ValueError('Invalid core allocation: ' + prefix)
        cores.update(rank_cores)
        if len(rows) > 1 and threads > 1:
            cpus = sorted(set(rank_cpus))
            if (len(cpus) != min(threads, int(row['allowed_cpus'])) or
                    any(cpu != cpus[i % len(cpus)] for i, cpu in enumerate(rank_cpus))):
                raise ValueError('Invalid hybrid binding: ' + str(rank_cpus))
    if len(hosts) != 1 or (gpu and len(devices) != len(rows)):
        raise ValueError('Expected distinct devices on one host: ' + prefix)


def launch_gpu2(launch, args):
    wrapper = ['/bin/bash', os.path.abspath('gpu_rank.sh')]
    for delay in (2, 5, None):
        cmd = launch + wrapper + args
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output, _ = process.communicate()
        getattr(sys.stdout, 'buffer', sys.stdout).write(output)
        if process.returncode == 0:
            return
        stages = (b'GPU count', b'GPU PCI address', b'Select GPU', b'Initialize CUDA')
        busy = any(stage + b': all CUDA-capable devices are busy or unavailable' in output
                   for stage in stages)
        invalid = any(stage + b': invalid device ordinal' in output for stage in stages)
        if delay is None or not (busy or (invalid and wrapper)):
            raise subprocess.CalledProcessError(process.returncode, cmd, output)
        if invalid:
            print('Retrying with the original MPI device visibility')
            wrapper = []
        print('Retrying CUDA initialization in %d s' % delay)
        time.sleep(delay)


def run_case(config, shape, folder, arch, extra, suffix=""):
    version, p, threads = config
    m, n, steps = shape
    gpu = version.startswith('gpu')
    binary = arch + '/poisson_cuda' if gpu else 'poisson_' + version
    exe = os.path.abspath(os.path.join('build', binary + suffix))
    prefix = os.path.join(folder, '%s_%dx%d' % (version, m, n))
    env = ['env', 'OMP_NUM_THREADS=%d' % threads, 'TASK1_PLACEMENT=' + prefix]
    if threads == 1:
        env.append('TASK1_PIN_CPU=lowest')
    if version in ('seq', 'omp'):
        launch = ['/polusfs/lsf/openmp/launchOpenMP.py', '/usr/bin/env'] + env[1:]
    else:
        launch = ['mpiexec', '-n', str(p)] + env
    args = [exe, str(m), str(n), prefix] + extra
    if steps:
        args += ['--steps', str(steps)]
    print('Running', os.path.basename(folder), version + suffix, m, n, 'steps', steps, 'P', p, 'T', threads)
    if version == 'gpu2':
        launch_gpu2(launch, args)
    elif version == 'hybrid':
        settings = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_WAIT_POLICY='PASSIVE')
        subprocess.check_call(launch + args, env=settings)
    else:
        subprocess.check_call(launch + args)
    rows = [read_rank(prefix + '_rank%d.txt' % i) for i in range(p)]
    check_binding(prefix, rows, threads, gpu)
    if version == 'hybrid' and os.path.basename(folder) == 'square':
        print('Logical CPUs per MPI rank:', ' '.join(r['allowed_cpus'] for r in rows))
    profile = '--profile' in extra
    metrics = timers + (phases if profile else [])
    for row in rows:
        if gpu and profile and (float(row['input_copy']) != 0 or float(row['grid_kernel']) <= 0):
            raise ValueError('Expected grid construction on GPU: ' + prefix)
        if ((int(row['M']), int(row['N']), int(row['steps'])) != shape
                or int(row['profile']) != int(profile)
                or row['mode'] != ('fixed' if steps else 'solve')
                or any(not 0 <= float(row[k]) < float('inf') for k in metrics)
                or not 0 < float(row['solve']) <= float(row['total'])
                or not 0 <= float(row['relative_residual']) < float('inf')):
            raise ValueError('Invalid measurements: ' + prefix)
        if '--limit' in extra:
            if int(row['iterations']) != int(extra[extra.index('--limit')+1]) or int(row['converged']):
                raise ValueError('Iteration limit ignored: ' + prefix)
        elif steps:
            if int(row['iterations']) != steps:
                raise ValueError('Incomplete fixed run: ' + prefix)
        elif int(row['converged']) != 1 or float(row['step_norm']) >= 1e-8:
            raise ValueError('No convergence: ' + prefix)
    if '--check' in extra and not 0 <= float(rows[0]['max_error']) < 1e-6:
        raise ValueError('Reference mismatch: ' + prefix)
    if len(set((row['iterations'], row['restarts']) for row in rows)) != 1:
        raise ValueError('Different iteration counts: ' + prefix)
    if sum(int(r['nx'])*int(r['ny']) for r in rows) != (m-1)*(n-1):
        raise ValueError('Invalid decomposition: ' + prefix)
    return rows


def run(group, dest, arch):
    configs = groups[group]
    tests = [('square', (80, 80, 0), []), ('uneven', (79, 84, 0), ['--profile']),
             ('zero', (20, 20, 0), ['--zero']), ('limit', (20, 20, 0), ['--limit', '1']),
             ('rollback', (20, 20, 0), ['--limit', '2', '--reject', '--profile']),
             ('fixed', (81, 77, 20), [])]
    for name, grid, extra in tests:
        folder = os.path.join(dest, name)
        os.mkdir(folder)
        for config in configs:
            run_case(config, grid, folder, arch, extra + ['--check'])

    cases = [(c, g) for g in grids for c in configs]
    compare = group == 'mpi' and os.environ.get('COMPARE_LAYOUT') == '1'
    if compare:
        os.mkdir(os.path.join(dest, 'native'))
    with open(os.path.join(dest, 'runs.tsv'), 'w') as log:
        cols = ['version', 'run', 'M', 'N', 'mode', 'steps', 'processes', 'threads',
                'iterations', 'restarts', 'converged', 'relative_residual']
        print('\t'.join(cols + timers), file=log)
        for trial in range(1, 7):
            label = 'profile' if trial == 6 else 'run%d' % trial
            folder = os.path.join(dest, label)
            os.mkdir(folder)
            if compare:
                os.mkdir(os.path.join(dest, 'native', label))
            order = cases[trial-1:] + cases[:trial-1]
            if trial % 2 == 0:
                order.reverse()
            for config, grid in order:
                extra = []
                if trial == 6:
                    extra.append('--profile')
                    if grid[2] == 0:
                        extra.append('--field')
                variants = ['', '-native'] if compare else ['']
                for suffix in (variants if trial % 2 else variants[::-1]):
                    path = os.path.join(dest, 'native', label) if suffix else folder
                    result = run_case(config, grid, path, arch, extra, suffix)
                    if not suffix:
                        rows = result
                row = [config[0], label] + [rows[0][key] for key in cols[2:]]
                row += ['%.12g' % max(float(r[key]) for r in rows) for key in timers]
                print('\t'.join(row), file=log)
                log.flush()


if __name__ == '__main__':
    run(*sys.argv[1:])
