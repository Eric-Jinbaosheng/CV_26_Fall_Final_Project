"""Recompute tables and plot data in Team 26's report. Python >= 3.11 and NumPy.
No GPU, network, dataset download or model weights needed for this evaluation replay.
"""
import csv
import hashlib
import gzip
import json
from pathlib import Path
from collections import Counter, defaultdict
import sys
from statistics import mean, median
from itertools import product
import numpy as np

if not __debug__:
    sys.exit('Run without -O so all consistency checks are active.')

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'recomputed'
OUT.mkdir(exist_ok=True)
GENS = ('cyclegan', 'turbo', 'ip2p', 'qwen')
STAGES = ('', '+expo', '+expo+noise', '+img')
KS = (1, 5, 10)

def read(name, subdir='tables'):
    path = ROOT/'results'/subdir/(name+'.csv')
    with path.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))

def save(stem, fields, rows):
    with (OUT/(stem+'.csv')).open('w',newline='',encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)

def check(x, y):
    if abs(float(x)-float(y)) > 1.e-7:
        raise ValueError(f'{x} and {y} differ')

pairs = read('pair_eligibility')
assert len(pairs)==len(set(r['pair_id'] for r in pairs))==2860
eligible = {r['pair_id']:r for r in pairs if r['status']=='included'}
assert len(eligible)==2596
assert all(min(int(r[x]) for x in ('n_positive_real','n_positive_twin'))>0 and
           int(r['extra_duplicate_exclusions'])==0 for r in eligible.values())
cluster = {q:(r['site'],int(r['recording'])) for q,r in eligible.items()}
labels = sorted(set(cluster.values()))
sites = sorted({s for s,_ in labels})
assert len(labels)==56 and len(sites)==5
sizes = Counter(cluster.values())
n = np.array([sizes[x] for x in labels])
idx = {c:i for i,c in enumerate(labels)}
print('Pair audit:',Counter(x['status'] for x in pairs))
audit = {r['site']:r for r in read('site_quality','audit')}
site_rows = []
for s in sites+['ALL']:
    full = [r for r in pairs if s=='ALL' or r['site']==s]
    sub = [r for r in full if r['status']=='included']
    t = audit[s]
    assert len(full)==int(t['matched']) and len(sub)==int(t['included'])
    nr = len(set(cluster[r['pair_id']] for r in sub))
    assert nr==int(t['eligible_recordings'])
    ns = len(set((r['site'],r['twin']) for r in sub))
    assert ns==int(t['eligible_unique_twins'])
    medians = [median(float(r[k]) for r in sub) for k in ('twin_distance_m','twin_angle_deg')]
    for v,k in zip(medians,('translation_p50_m','view_axis_p50_deg')):
        check(v,t[k])
    site_rows.append([s,t['official_night'],len(full),len(sub),nr,ns,*medians])
save('coverage','site official paired retained recordings distinct_source median_m median_deg',site_rows)
# Night recording is the sampling unit. Recover integer hit totals from the
# per-recording real/day baselines. The joint resampling preserves pairing.
hits = {}
baselines=read('baseline_metrics')
for a in ('real','day','cyclegan','ip2p'):
    arr = np.zeros((len(labels),3),dtype=np.int64)
    records = [r for r in baselines if r['variant']==a and r['recording']!='ALL']
    assert len(records)==len(labels)
    for r in records:
        i = idx[r['site'],int(r['recording'])]
        assert n[i]==int(r['n_queries'])
        for j,k in enumerate(KS):
            value = float(r[f'recall_at_{k}'])*n[i]/100
            check(round(value),value)
            arr[i,j] = round(value)
    hits[a] = arr
synth = read('synthetic_ranks')
assert len(synth)==len(eligible) and {r['pair_id'] for r in synth}==set(eligible)
for a,stage in product(GENS,STAGES):
    arr = np.zeros_like(hits['real'])
    for row in synth:
        rank=int(row[a+stage])
        assert rank>=1
        arr[idx[cluster[row['pair_id']]]] += np.array(KS)>=rank
    if a+stage in hits:
        assert np.array_equal(arr,hits[a+stage])
    hits[a+stage]=arr
rng=np.random.default_rng(0)
W=np.zeros((10000,len(labels)),dtype=np.int64)
for site in sites:
    cols = [i for i,c in enumerate(labels) if c[0]==site]
    m=len(cols)
    W[:,cols]=rng.multinomial(m,np.ones(m)/m,size=len(W))
den=W@n
def stats(delta):
    lo,hi=np.percentile(100*(W@delta)/den,[2.5,97.5])
    return (float(100*delta.sum()/n.sum()),float(lo),float(hi))
def recall(mat):
    return 100*mat.sum(axis=0)/n.sum()

queries=[]
base_check = {r['variant']:r for r in read('paired_deltas') if r['k']=='1'}
for a in ('real','day',*GENS):
    gap=stats((hits[a]-hits['real'])[:,0])
    if a in base_check:
        for k,v in zip(['delta_pp','ci_low_pp','ci_high_pp'],gap):
            check(v,base_check[a][k])
    queries.append([a,int(hits[a][:,0].sum()),*recall(hits[a]),*gap])
    print(a,'R@1/5/10, gap and interval',*(f'{v:.2f}' for v in queries[-1][2:]))
save('query','image hits1 R1 R5 R10 gap_to_real_pp low95 high95',queries)
# The original matches use numeric recording IDs. Later ablations load
# the same IDs as CSV strings, sorting e.g. '10' before '2'. Apply the
# same random bootstrap weights in that order to reproduce the endpoints.
order=sorted(range(len(labels)),key=lambda i:(labels[i][0],str(labels[i][1])))
W=W[:,np.argsort(order)]
den=W@n
staged=[]
for g in GENS:
    vals=[recall(hits[g+s])[0] for s in STAGES]
    total=stats((hits[g+'+img']-hits[g])[:,0])
    staged.append([g,*vals,*np.diff(vals),*total])
    print(g,'stages and changes',*(f'{x:.2f}' for x in staged[-1][1:]))
save('camera','model clean exposed noisy full exposure_step noise_step blur_step total_pp low95 high95',staged)
# Independent sweeps restart at a freshly extracted clean descriptor.
sweeps=defaultdict(lambda:np.zeros_like(hits['real']))
seen=defaultdict(set)
ref_rank={r['pair_id']:r for r in synth}
clean_differences=Counter()
with gzip.open(ROOT/'results/strength_results/per_query_ranks.csv.gz','rt') as f:
    for r in csv.DictReader(f):
        key = r['generator'],r['factor'],float(r['level'])
        q=r['pair_id']
        assert q not in seen[key] and int(r['first_positive_rank'])>=1
        if r['factor']=='clean':
            old_rank=int(ref_rank[q][r['generator']])
            new_rank=int(r['first_positive_rank'])
            if any((old_rank<=k)!=(new_rank<=k) for k in KS):
                clean_differences[r['generator']]+=1
        seen[key].add(q)
        sweeps[key][idx[cluster[q]]] += np.array(KS)>=int(r['first_positive_rank'])
assert len(seen)==14 and all(v==set(eligible) for v in seen.values())
assert clean_differences==Counter({'cyclegan':3})
print('Clean controls differing at any cutoff:',dict(clean_differences))
sweep_rows=[]
for key,arr in sorted(sweeps.items()):
    g,fac,level=key
    delta=stats((arr-sweeps[g,'clean',0])[:,0])
    sweep_rows.append([g,fac,level,*recall(arr),*delta])
    if fac!='clean':
        match=next(r for r in read('paired_differences','strength_results') if
          (r['generator'],r['factor'],float(r['level']),r['k'])==(*key,'1'))
        for k,v in zip(('delta_pp','ci_low_pp','ci_high_pp'),delta):
            check(v,match[k])
save('strength','model factor level R1 R5 R10 change_pp low95 high95',sweep_rows)
# Verify the displayed pairs, the real-vs-synthetic outcomes and the
# published viewpoint strata. Individual real query ranks are not required.
outcomes=read('outcome_counts')
assert sum(int(x['n']) for x in outcomes)==len(eligible)
for a in ('real','cyclegan','ip2p'):
    assert sum(int(x['n'])*int(x[a+'_hit']) for x in outcomes)==hits[a][:,0].sum()
# Manifest hashes refer to full-resolution originals. Check the distributed
# JPEGs against the original set of display exports instead.
display_hashes=json.loads((ROOT/'display_hashes.json').read_text())
for row in read('case_manifest'):
    for image in ('query','gallery'):
        filename=ROOT/'results'/row[image+'_display']
        assert hashlib.sha256(filename.read_bytes()).hexdigest()==display_hashes[row[image+'_display']]
    assert row['pair_id'] in eligible
    if row['variant']!='real':
        assert row['first_positive_rank']==ref_rank[row['pair_id']][row['variant']]
save('examples','case site variant rank top1_m top1_deg pattern_count',
    ([r[k] for k in ('case','site','variant','first_positive_rank','top1_distance_m',
      'top1_view_angle_deg','pattern_n')] for r in read('case_manifest') if r['case'] in ('case_02','case_03')))
view = {(x['dimension'],x['variant'],int(x['bin_id'])):x for x in read('viewpoint_metrics') if x['site']=='ALL'}
views=[]
for r in read('viewpoint_high_minus_low'):
    if r['k']!='1': continue
    dim,g=r['dimension'],r['generator']
    gaps=[]
    for i in range(3):
        v=view[dim,g,i]
        gaps.append(float(v['recall_at_1'])-float(view[dim,'real',i]['recall_at_1']))
    check(gaps[2]-gaps[0],r['high_minus_low_gap_pp'])
    views.append([dim,g,*gaps,gaps[2]-gaps[0],r['ci_low_pp'],r['ci_high_pp']])
save('viewpoint','factor model gap_low gap_mid gap_high high_minus_low low95 high95',views)
# Each run contributes one equal-weight percentage. Seed 2 is excluded
# from every comparator in the supplemental two-seed table.
ft=read('finetune_site_seeds')
grid={(r['arm'],r['held_out_site'],int(r['seed'])):np.array([float(r[f'night_r{k}_pct']) for k in KS]) for r in ft}
assert len(ft)==len(grid)==190
primary=['real',*GENS,*(g+'_imgimg' for g in GENS)]
aux=['aria','aria_imgimg','ariab','ariab_imgimg']
assert set(grid)==set(product(primary+['day'],sites,range(3))) | set(product(aux,sites,range(2)))
raw=json.loads((ROOT/'run_metadata.json').read_text())
keys=set()
for r in raw:
    assert tuple(r[x] for x in ('iters','P','K','res','lr','n_blocks'))==(1500,32,4,322,1e-5,4)
    a=r['arm']+('_imgimg' if r['img']=='img' else '')
    key=(a,r['test_site'],r['seed'])
    assert key not in keys
    keys.add(key)
    for k,v in zip(KS,grid[key]):check(v,r['query_night'][f'R@{k}'])
assert keys==set(grid)
def score(a, subset=sites, seeds=3):
    return np.mean([grid[a,s,t] for s,t in product(subset,range(seeds))],axis=0)
save('training','arm R1 R5 R10',([a,*score(a)] for a in primary+['day']))
save('matched_seeds','arm R1 R5 R10',([a,*score(a,seeds=2)] for a in primary+['day']+aux))
gains=[]
for g in GENS:
    b=g+'_imgimg'
    v=[(score(b,[s])-score(g,[s]))[0] for s in sites]
    gains.append([g,*v,mean(v)])
    print(g,'site gains',*(f'{x:+.2f}' for x in v),'mean',f'{mean(v):+.2f}')
assert sum(x>0 for row in gains for x in row[1:-1])==19
save('site_gains','model '+' '.join(sites)+' mean',gains)
def diff(subset):
    return (score('cyclegan_imgimg',subset)-score('turbo_imgimg',subset))[0]
save('sensitivity','omitted_site CycleGAN_minus_Turbo_pp',[[s,diff([t for t in sites if t!=s])] for s in sites]+[['none',diff(sites)]])
print('Real baseline minus original Turbo and adjusted CycleGAN',
      *(f'{(score("real")-score(a))[0]:.2f}' for a in ('turbo','cyclegan_imgimg')))
print('Verified 2,596 matched pairs, 36,344 sweep ranks and 190 site/seed records.')
print('CSV files are in',OUT)
