from __future__ import print_function
from array import array
from collections import defaultdict
import csv
import math
import os
import sys
import tarfile

from run import groups, grids, phases, timers


def read(archive, name):
    return archive.extractfile('data/' + name).read()


def table(rows):
    return list(csv.DictReader(rows.decode('ascii').splitlines(), delimiter='\t'))


def field(archive, prefix, count):
    values = array('d', read(archive, prefix + '_field.bin'))
    if sys.byteorder != 'little':
        values.byteswap()
    if len(values) != count or not all(math.isfinite(x) for x in values):
        raise ValueError('Invalid solution: ' + prefix)
    return values


def compare(a, b, label):
    error = max(abs(x-y) for x, y in zip(a, b))
    if error >= 1e-6:
        raise ValueError('%s: max difference %g' % (label, error))
    return error


def write(folder, name, columns, rows):
    with open(os.path.join(folder, name + '.tsv'), 'w', newline='') as f:
        writer = csv.writer(f, delimiter='\t', lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)


def analyze(paths, folder):
    runs = defaultdict(list)
    configs = {}
    profiles, raw, checks = [], [], []
    reference, first_gpu = {}, {}
    for group in ('cpu', 'mpi', 'gpu1', 'gpu2'):
        with tarfile.open(paths[group], 'r:gz') as archive:
            if read(archive, 'status').strip() != b'0':
                raise ValueError('Failed job: ' + group)
            data = table(read(archive, 'runs.tsv'))
            if len(data) != 6*len(grids)*len(groups[group]):
                raise ValueError('Incomplete series: ' + group)
            for version, p, threads in groups[group]:
                configs[version] = (p, threads)
                for m, n, steps in grids:
                    key = (version, m, n)
                    mode = 'fixed' if steps else 'solve'
                    records = [r for r in data if (r['version'], int(r['M']), int(r['N'])) == key]
                    if sorted(r['run'] for r in records) != ['profile'] + ['run%d' % i for i in range(1, 6)]:
                        raise ValueError('Missing or repeated run: %s' % (key,))
                    for r in records:
                        if ((int(r['processes']), int(r['threads'])) != (p, threads)
                                or r['mode'] != mode or int(r['steps']) != steps
                                or (steps and int(r['iterations']) != steps)
                                or (not steps and r['converged'] != '1')
                                or not 0 < float(r['solve']) <= float(r['total']) < float('inf')):
                            raise ValueError('Inconsistent measurement: %s' % (key,))
                        if r['run'] != 'profile':
                            runs[key].append(r)
                            raw.append([r[c] for c in r])
                    prefix = 'profile/%s_%dx%d' % key
                    ranks = []
                    for rank in range(p):
                        name = prefix + '_rank%d.txt' % rank
                        row = dict(l.split() for l in read(archive, name).decode('ascii').splitlines())
                        if row['profile'] != '1' or int(row['rank']) != rank:
                            raise ValueError('Invalid profile: ' + name)
                        ranks.append(row)
                    if version.startswith('gpu') and len(set(r['device'] for r in ranks)) != p:
                        raise ValueError('GPU assignment mismatch')
                    maxima = [max(float(r[k]) for r in ranks) for k in timers + phases]
                    profiles.append([version, m, n, mode, steps] + maxima)
                    if not steps:
                        w = field(archive, prefix, (m-1)*(n-1))
                        if version == 'seq':
                            reference[m] = w
                        else:
                            checks.append([m, n, 'seq', version, compare(w, reference[m], prefix)])
                        if version == 'gpu1':
                            first_gpu[m] = w
                        if version == 'gpu2':
                            checks.append([m, n, 'gpu1', version, compare(w, first_gpu[m], prefix)])

    results, comparisons = [], []
    for m, n, steps in grids:
        for metric in ('solve', 'total'):
            times = {v: sorted(float(r[metric]) for r in runs[v, m, n]) for v in configs}
            for version, (p, threads) in configs.items():
                values = times[version]
                speedup = times['seq'][2]/values[2]
                results.append([version, m, n, steps, p, threads, metric, values[0], values[2],
                                sum(values)/5, values[4], speedup, speedup/(p*threads)])
            for version in ('gpu1', 'gpu2'):
                for base in ('omp', 'mpi', 'hybrid'):
                    ratio = times[base][2]/times[version][2]
                    comparisons.append([version, m, n, steps, metric, base, ratio, int(ratio >= 1)])
            if metric == 'solve':
                print('%dx%d  %-8s' % (m, n, '20 steps' if steps else 'solve'),
                      ' '.join('%s=%.5fs' % (v, times[v][2]) for v in times))
    write(folder, 'runs', list(data[0].keys()), raw)
    write(folder, 'summary', 'version M N steps P T metric min median mean max speedup efficiency'.split(), results)
    write(folder, 'profiles', ['version', 'M', 'N', 'mode', 'steps'] + timers + phases, profiles)
    write(folder, 'errors', 'M N reference version max_error'.split(), checks)
    write(folder, 'comparison', 'version M N steps metric baseline cpu_over_gpu gpu_at_least_as_fast'.split(), comparisons)
    print('Maximum field difference: %.5g' % max(row[-1] for row in checks))
    print('GPU comparisons below CPU speed:', sum(r[-1] == 0 for r in comparisons),
          'of', len(comparisons), '(see comparison.tsv)')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Usage: python3 analyze.py results-directory')
    folder = sys.argv[1]
    paths = {}
    for group in groups:
        files = [os.path.join(d, group + '.tar.gz') for d, _, names in os.walk(folder)
                 if group + '.tar.gz' in names]
        if len(files) != 1:
            sys.exit('Expected one %s.tar.gz, found %d' % (group, len(files)))
        paths[group] = files[0]
    analyze(paths, folder)
