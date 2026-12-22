"""List or run the 190 MegaLoc conditions in the report.

Only prints commands unless --run is present. The original project's training
script and its input data must be installed before executing these commands.
"""
import argparse
import gzip
import json
from pathlib import Path
import shlex
import subprocess
import sys
from export_runs import SITES, ARMS
BASE=Path(__file__).resolve().parents[1]

def jobs(root,site,arm,seed):
    with gzip.open(BASE/'pipeline/report_runs.json.gz','rt') as f:
        grid=json.load(f)['e2']
    for key,r in sorted(grid.items()):
        test,condition,sd,_=key.split('/')
        if site and site!=test or arm and arm!=condition or seed is not None and r['seed']!=seed:
            continue
        if r['test_site']!=test or sd!='seed'+str(r['seed']) or r['arm']+('_imgimg' if r['img']=='img' else '')!=condition:
            raise ValueError('Inconsistent export '+key)
        cmd=[sys.executable,'code/train_megaloc.py','--test_site',test,'--seed',str(r['seed']),'--arm',r['arm'],'--workers',str(r['workers'])]
        if r['img']:cmd+=['--img',r['img']]
        yield cmd,root/'outputs/e2'/key,r

def verify(path,expected):
    actual=json.loads(path.read_text())
    for k in ('seed','arm','img','test_site','P','K','lr','n_blocks','res','iters','twin_key','no_own_source'):
        if actual[k]!=expected[k]:raise ValueError(f'{path} unexpected {k}')
    if any(actual.get(k) for k in ('smoke','coverage','eval_only','night_mask','real_fix','gsv')):
        raise ValueError(f'{path} unexpected options')
    for k in ('R@1','R@5','R@10'):
        if not 0<=float(actual['query_night'][k])<=100:raise ValueError(f'{path} invalid {k}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=BASE,help='Project root in a separate workspace')
    p.add_argument('--site',choices=SITES)
    p.add_argument('--arm',choices=ARMS,help='e.g. turbo or turbo_imgimg')
    p.add_argument('--seed',type=int,choices=[0,1,2])
    p.add_argument('--run',action='store_true',help='Actually execute selected runs in sequence')
    a=p.parse_args()
    root=a.root.resolve()
    selection=list(jobs(root,a.site,a.arm,a.seed))
    if not selection:p.error('No such run in report grid. Aria uses seeds 0 and 1.')
    if a.run and not (root/'code/train_megaloc.py').is_file():
        p.error('Missing code/train_megaloc.py. Provide the original workspace with --root.')
    for cmd,out,ref in selection:
        if a.run and out.is_file():
            verify(out,ref)
            print('Already complete',out)
            continue
        print(shlex.join(cmd),flush=True)
        if a.run:
            subprocess.run(cmd,cwd=root,check=True)
            verify(out,ref)
    print(len(selection),'runs checked' if a.run else 'planned runs. No processes launched.',file=sys.stderr)

if __name__=='__main__':main()
