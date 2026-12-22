"""Rebuild the fixed-probe ranks and training tables from original JSON exports.

Use --runs for a freshly completed pipeline, or omit it for the included snapshot.
Writes to a separate directory and never alters input files.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import math
from check_gallery import EXTRA, regenerate

ROOT=Path(__file__).resolve().parents[1]
SITES=('bodleian-library','hb-allen-centre','keble-college','observatory-quarter','oxford-robotics-institute')
GENS=('cyclegan','turbo','ip2p','qwen')
ARMS=['real','day']+[v+s for v in GENS+('aria','ariab') for s in ('','_imgimg')]
VARIANTS=[v+s for v in GENS for s in ('','+expo','+expo+noise','+img')]
META=('test_site','arm','seed','img','twin_key','no_own_source','iters','P','K','res','lr','n_blocks','query_night')

def require(ok,msg):
    if not ok: raise ValueError(msg)

def readcsv(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,help='Output root containing e1, e2 and b2 directories')
    parser.add_argument('--pairs',type=Path,help='Custom path to the shared-gallery eligibility file')
    parser.add_argument('--out',type=Path,default=ROOT/'recomputed'/'from_runs')
    parser.add_argument('--verify',action='store_true',help='Require exact equality with the published raw-score exports')
    parser.add_argument('--b2',type=Path,help='Optional B2 per_query.csv with real-night ranks')
    args=parser.parse_args()
    if not args.b2 and args.runs:
        args.b2 = args.runs/'b2'/'per_query.csv'
    if not args.b2 and (ROOT/'pipeline'/'real_ranks.csv').is_file():
        args.b2 = ROOT/'pipeline'/'real_ranks.csv'
    snapshot=None
    if args.runs is None:
        with gzip.open(ROOT/'pipeline'/'report_runs.json.gz','rt') as f: snapshot=json.load(f)
    def load(stage,name):
        if snapshot is not None:return snapshot[stage][name]
        return json.loads((args.runs/stage/name).read_text())
    tables=ROOT/'results'/'tables'
    pairs=args.pairs or ((args.runs/'b2' if args.runs else tables)/'pair_eligibility.csv')
    rows=readcsv(pairs)
    paired={r['pair_id']:r for r in rows}
    require(len(paired)==len(rows)==2860,'Expected one entry per matched night image')
    seen=set()
    rankrows=[]
    all_ranks={}
    for site in SITES:
        scene=load('e1',site+'/e1.json')
        r=scene['ranks']
        require(scene['scene']==site and len(scene['query'])==len(scene['twin'])==scene['n'],site)
        require(all(len(r[v+'|sessout'])==scene['n'] for v in VARIANTS+EXTRA),'Missing or incomplete session-excluded rankings')
        for i,(q,t) in enumerate(zip(scene['query'],scene['twin'],strict=True)):
            pid=site+'/'+q
            require(pid not in seen and paired[pid]['twin']==t,'Duplicate or incorrect source for '+pid)
            seen.add(pid)
            m=paired[pid]
            if m['status']!='included':continue
            require(int(m['extra_duplicate_exclusions'])==0 and min(int(m[k]) for k in ('n_positive_real','n_positive_twin'))>0,'Incompatible gallery '+pid)
            values={v:r[v+'|sessout'][i] for v in VARIANTS+EXTRA}
            require(all(type(x) is int and 0<=x<int(m['candidate_count']) for x in values.values()),pid)
            all_ranks[pid]={v:x+1 for v,x in values.items()}
            scores=[all_ranks[pid][v] for v in VARIANTS]
            require(min(scores)>=1 and max(scores)<=int(m['candidate_count']),'Bad one-based rank '+pid)
            rankrows.append([pid,*scores])
    require(seen==set(paired) and len(rankrows)==2596,'Pair ID mismatch')
    training=[]; metadata=[]
    for a in ARMS:
        for site in SITES:
            for seed in range(2 if a.startswith('aria') else 3):
                rel=f'{site}/{a}/seed{seed}/result.json'
                run=load('e2',rel)
                require((run['test_site'],run['seed'],run['arm'],run['img'])==(site,seed,a.split('_')[0],'img' if a.endswith('_imgimg') else None),rel)
                require(tuple(run[k] for k in ('iters','P','K','res','lr','n_blocks','twin_key','no_own_source'))==(1500,32,4,322,1e-5,4,'twin',False),rel)
                require(not any(run.get(k) for k in ('smoke','coverage','eval_only','night_mask','real_fix','gsv')) and run.get('day_date','any')=='any',rel)
                vals=[run['query_night']['R@'+str(k)] for k in (1,5,10)]
                require(all(math.isfinite(x) and 0<=x<=100 for x in vals) and vals==sorted(vals),rel)
                training.append([a,site,seed,*vals,'outputs/e2/'+rel])
                metadata.append({k:run[k] for k in META})
    require(len(training)==190,'Incomplete training grid')
    out=args.out.resolve()
    require(out!=tables.resolve() and out!=ROOT,'Choose a separate output directory')
    out.mkdir(parents=True,exist_ok=True)
    regenerate({k:paired[k] for k in all_ranks},all_ranks,out,args.b2,args.verify)
    for name,header,values in [('synthetic_ranks.csv',['pair_id',*VARIANTS],rankrows),
                 ('finetune_site_seeds.csv','arm held_out_site seed night_r1_pct night_r5_pct night_r10_pct source'.split(),training)]:
        with (out/name).open('w',newline='') as f:
            wr=csv.writer(f);wr.writerow(header);wr.writerows(values)
        if args.verify:require(readcsv(out/name)==readcsv(tables/name),'Mismatch in '+name)
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if args.verify:require(metadata==json.loads((ROOT/'run_metadata.json').read_text()),'Run metadata mismatch')
    print('Rebuilt 2,596 x 16 synthetic ranks and 190 fine-tuning records.')
    if args.verify:print('All ranks, run fields and scores agree with the archived report inputs.')

if __name__=='__main__':main()
