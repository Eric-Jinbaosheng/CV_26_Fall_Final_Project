"""Check and rebuild the baseline and pose strata from session-excluded ranks.

The original E1 real-night ranks include the source session. Never use them in
this evaluation. Real-night summaries are carried over from B2 unless the B2
per-query export is present.
"""
import csv
from collections import defaultdict
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 5, 10)
DIMS = {'translation_m': ('twin_distance_m', 1.0), 'view_axis_deg': ('twin_angle_deg', 10.0)}
EXTRA = ['day', 'cyclegan+blur', 'ip2p+blur']


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def read_real(path, pairs):
    if not path:
        return {}
    found = {}
    for row in rows(path):
        if row['variant'] != 'real':
            continue
        pid = row['pair_id']
        if pid in found or pid not in pairs:
            raise ValueError('Unexpected or repeated B2 query ' + pid)
        hit = int(row['first_positive_rank'])
        if not 1 <= hit <= int(pairs[pid]['candidate_count']):
            raise ValueError('Invalid matched-gallery rank ' + pid)
        if any(int(row['hit_at_' + str(k)]) != int(hit <= k) for k in KS):
            raise ValueError('B2 hit flags disagree with rank ' + pid)
        found[pid] = hit
    if set(found) != set(pairs):
        raise ValueError('Incomplete B2 real-query file')
    return found


def regenerate(pairs, ranks, out, real_file=None, verify=False):
    real = read_real(real_file, pairs)
    by_recording, by_offset = defaultdict(list), defaultdict(list)
    for pid, r in pairs.items():
        if real:
            ranks[pid]['real'] = real[pid]
        site, rec = r['site'], r['recording']
        for key in (('ALL', 'ALL'), (site, 'ALL'), (site, rec)):
            by_recording[key].append(pid)
        for dim, (name, limit) in DIMS.items():
            x = float(r[name])
            if not 0 <= x <= limit + 1e-8:
                raise ValueError('Out-of-range pose offset ' + pid)
            b = str(int(x >= limit/3) + int(x >= 2*limit/3))
            for s in (site, 'ALL'):
                by_offset[s, dim, b].append(pid)
    if len(by_recording) != 62 or len(by_offset) != 36:
        raise ValueError('Unexpected number of recording or viewpoint groups')
    for filename, groups, names, count in (
        ('baseline_metrics.csv', by_recording, ('site', 'recording'), 'n_queries'),
        ('viewpoint_metrics.csv', by_offset, ('site', 'dimension', 'bin_id'), 'n_pairs'),
    ):
        template = rows(ROOT/'results'/'tables'/filename)
        updated = 0
        for r in template:
            ids = groups[tuple(r[k] for k in names)]
            if int(r[count]) != len(ids):
                raise ValueError('Group count mismatch in ' + filename)
            if 'n_recordings' in r and int(r['n_recordings']) != len({
                (pairs[i]['site'], pairs[i]['recording']) for i in ids
            }):
                raise ValueError('Recording count mismatch in ' + filename)
            v = r['variant']
            if v == 'real' and not real:
                continue
            for k in KS:
                key = f'recall_at_{k}'
                value = 100*sum(ranks[i][v] <= k for i in ids)/len(ids)
                if verify and not math.isclose(value, float(r[key]), abs_tol=1e-9):
                    raise ValueError(f'{filename} {v} {r["site"]} {key} {value} vs {r[key]}')
                r[key] = value
            updated += 1
        with (out/filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(template[0]))
            writer.writeheader()
            writer.writerows(template)
        print(f'{filename} rebuilt {updated} rows, retained {len(template)-updated} real-night rows from B2/B3.')
