"""Evaluate all four generators directly from MegaLoc HDF5 caches, using B2 rules.

No image generation, HLOC import or GPU is needed. Only a new output directory
is created. Requires the original ODN files, twin lists and HDF5 descriptors.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
from export_runs import VARIANTS, SITES

BASE = Path(__file__).resolve().parents[1]
CONDITIONS = ('real', 'day', *VARIANTS, 'cyclegan+blur', 'ip2p+blur')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=BASE, help='Read-only experiment root')
    parser.add_argument('--out', type=Path, required=True, help='New, separate output folder')
    args = parser.parse_args()
    project = args.root.resolve()
    out = args.out.resolve()
    if out.exists():
        parser.error(f'Output already exists: {out}')
    if not __debug__:
        parser.error('Run without -O')
    need = [project/'data/odn/aria']
    for site in SITES:
        need.append(project/'outputs/twins'/f'{site}.json')
        for v in ('db', *CONDITIONS):
            need.append(project/'outputs/e1'/site/f'gfeat-{v}.h5')
    missing = [str(f) for f in need if not f.exists()]
    if missing:
        parser.error(f'Missing {len(missing)} inputs including ' + ', '.join(missing[:3]))
    sys.path.insert(0, str(BASE/'analysis'))
    import evaluate_b2 as b2
    import odn_common
    b2.PROJECT = project
    odn_common.ROOT = project
    odn_common.ODN = project/'data/odn/aria'
    b2.VARIANTS = CONDITIONS
    out.mkdir(parents=True, exist_ok=False)
    inputs, details, pairs = [], [], []
    with (out/'top10.jsonl').open('x') as top:
        for site in SITES:
            rows, audit = b2.evaluate_site(site, top, inputs)
            details.extend(rows)
            pairs.extend(audit)
    ok = [r['pair_id'] for r in pairs if r['status'] == 'included']
    if not ok or len(set(ok)) != len(ok) or len(details) != len(ok)*len(CONDITIONS):
        raise ValueError('Incomplete shared-gallery rankings')
    metrics = b2.summarize(details)
    deltas = b2.paired_gaps(details)
    for name, rows in [('per_query', details), ('pair_eligibility', pairs), ('source_files', inputs),
                       ('baseline_metrics', metrics), ('paired_deltas', deltas)]:
        b2.write_csv(out/f'{name}.csv', rows)
    ranks = {(r['pair_id'], r['variant']): r['first_positive_rank'] for r in details}
    with (out/'synthetic_ranks.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['pair_id', *VARIANTS])
        for pid in ok:
            w.writerow([pid, *(ranks[pid,v] for v in VARIANTS)])
    conf = dict(candidate_pairs=len(pairs), included=len(ok), variants=CONDITIONS,
                seed=b2.SEED, bootstrap_replicates=b2.BOOTSTRAPS, distance_m_strict=b2.DIST_M,
                optical_axis_angle_deg_strict=b2.ANGLE_DEG,
                evaluator_sha256=b2.sha256(Path(b2.__file__)),
                data_helper_sha256=b2.sha256(Path(odn_common.__file__)))
    (out/'config.json').write_text(json.dumps(conf, indent=2)+'\n')
    print(f'{len(ok)} of {len(pairs)} pairs, {len(CONDITIONS)} conditions. Ranked by shared-gallery dot product.')
    for r in metrics:
        if r['site']=='ALL':
            print(f"{r['variant']:24} R@1 {r['recall_at_1']:6.2f}")


if __name__ == '__main__':
    main()
