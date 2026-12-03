import csv
import hashlib
import itertools
import json
import math
import statistics
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
work = root / 'results/aria'
sites = 'bodleian-library hb-allen-centre keble-college observatory-quarter oxford-robotics-institute'.split()
labels = {'real':'Real night', 'turbo':'CycleGAN-Turbo', 'cyclegan':'CycleGAN', 'aria_imgimg':'Aria + imaging degradation', 'ip2p':'InstructPix2Pix', 'aria':'Aria', 'day':'Day-only'}
metrics = ['R@1', 'R@5', 'R@10']
b4 = {r['source_result']:r for r in csv.DictReader((root/'results/b4/finetune_metrics.csv').open()) if int(r['seed']) in (0, 1)}
rows = {}
with tarfile.open(work/'matched_inputs.tar.gz') as archive:
    for member in archive:
        raw = archive.extractfile(member).read()
        _, _, site, arm, seed, _ = Path(member.name).parts
        run = json.loads(raw)
        key = (site, arm, int(seed[4:]))
        assert key not in rows and (site, key[-1]) == (run['test_site'],run['seed'])
        assert run['arm'] == arm.split('_')[0] and run['img'] == ('img' if arm=='aria_imgimg' else None)
        assert (run['iters'],run['P'],run['K'],run['res'],run['lr'],run['n_blocks'])==(1500,32,4,322,1e-5,4)
        vals=[run['query_night'][m] for m in metrics]
        assert not run.get('smoke', False) and all(math.isfinite(v) and 0<=v<=100 for v in vals) and vals==sorted(vals)
        if not arm.startswith('aria'):
            old = b4[member.name]
            assert hashlib.sha256(raw).hexdigest()==old['source_sha256']
            assert all(v==float(old[f'night_recall_at_{m[2:]}_pct']) for m,v in zip(metrics,vals))
        rows[key]=vals
assert set(rows)==set(itertools.product(sites,labels,[0,1])) and len(b4)==50
means={a:[statistics.mean(rows[s,a,k][i] for s,k in itertools.product(sites,[0,1])) for i in range(3)] for a in labels}
sites_r1={s:{a:statistics.mean(rows[s,a,k][0] for k in (0,1)) for a in labels} for s in sites}
d={'labels':labels,'means':means,'sites':sites_r1}
(work/'comparison.json').write_text(json.dumps(d,indent=2)+'\n')
print('\n'.join(f'{labels[a]}: {vs}' for a,vs in means.items()))
print('Aria imaging lift, gaps to Turbo, Real:',means['aria_imgimg'][0]-means['aria'][0],means['turbo'][0]-means['aria_imgimg'][0],means['real'][0]-means['aria_imgimg'][0])
report=['# Aria and B4 matched comparison', '', 'All five Aria fold logs ended with done on 6 December 2026. The final fold finished at 18:39:03 EST (Oxford Robotics Institute). At 19:31 EST the five enclosing Slurm allocations still showed RUNNING. This comparison used existing results only.', '',
'The 20 Aria results and 50 B4 results in matched_inputs.tar.gz cover the same five held-out Oxford sites, seeds 0 and 1, and seven MegaLoc training groups. All 50 baseline files match the source SHA-256 digests in the original B4 finetune_metrics.csv. Each of the ten site/seed pairs has equal weight per group. Recall measures real night queries against the daytime gallery. Each model used 1,500 iterations, P=32, K=4, resolution 322, learning rate 0.00001 and four fine-tuned backbone blocks.', '',
'| Training images | R@1 (%) | R@5 (%) | R@10 (%) |','|---|---:|---:|---:|']
for a in labels: report.append('| '+labels[a]+' | '+' | '.join(f'{v:.2f}' for v in means[a])+' |')
report+=['','## Site means for Recall@1','', '| Held-out site | Real night | CycleGAN-Turbo | Aria | Aria + imaging degradation |','|---|---:|---:|---:|---:|']
for site,vals in sites_r1.items(): report.append('| '+site+' | '+' | '.join(f'{vals[a]:.2f}%' for a in ('real','turbo','aria','aria_imgimg'))+' |')
report+=['','Aria with imaging degradation gained 1.76 percentage points over plain Aria in mean night R@1. All five site averages increased. The imaging variant averaged 3.12 points below CycleGAN-Turbo and 9.23 below real-night training. The separate three-seed B4 slide reports a 5.71-point gap between real night and Turbo. The matched two-seed gap between those two groups is 6.12 points. All differences use unrounded means.', '',
'Input paths follow outputs/e2/<site>/<arm>/seed<seed>/result.json in the project. The calibrated preset applies to synthetic training images. See code/jobs/aria_fold.sh and code/train_megaloc.py. The associated Slurm allocations are 25842710 (Bodleian), 25842709 (HB Allen), 25747548 (Keble), 25831654 (Observatory) and 25769223 (Oxford Robotics). No job was submitted for this summary.','']
(work/'report.md').write_text('\n'.join(report))
