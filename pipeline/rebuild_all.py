"""Offline regeneration of the report tables, checking CSV values and exact plot files."""
import subprocess, sys, tempfile, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def run(script,*args,cwd=ROOT):
    subprocess.run([sys.executable,script,*args],cwd=cwd,check=True)

def main():
    if not __debug__: raise SystemExit('Run without -O to enable consistency checks.')
    with tempfile.TemporaryDirectory(prefix='team26-rebuild-') as d:
        p=Path(d)
        run('pipeline/export_runs.py','--out',str(p/'raw'),'--verify')
        for f in ('reproduce.py','plot_data.py','display_hashes.json'):
            shutil.copyfile(ROOT/f,p/f)
        shutil.copytree(ROOT/'results',p/'results')
        (p/'analysis').mkdir()
        shutil.copyfile(ROOT/'analysis/presentation_results.py',p/'analysis/presentation_results.py')
        for f in ('synthetic_ranks.csv','finetune_site_seeds.csv','baseline_metrics.csv','viewpoint_metrics.csv'):
            shutil.copyfile(p/'raw'/f,p/'results/tables'/f)
        shutil.copyfile(p/'raw/run_metadata.json',p/'run_metadata.json')
        for f in ('analysis/presentation_results.py','reproduce.py','plot_data.py'):
            run(f,cwd=p)
        expected=ROOT/'expected'
        actual=p/'recomputed'
        names={f.name for f in expected.iterdir() if f.suffix in ('.csv','.tex')}
        if not names or names!={f.name for f in actual.iterdir()}:
            raise ValueError('Unexpected output set')
        import csv,math
        def agrees(a,b):
            if a==b:return True
            try:return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-9)
            except ValueError:return False
        for name in sorted(names):
            a,b=actual/name,expected/name
            if a.read_bytes()==b.read_bytes():continue
            if a.suffix=='.tex':raise ValueError('Check plot data in '+name)
            with a.open(newline='') as f,b.open(newline='') as g:
                for i,(row,ref) in enumerate(zip(csv.reader(f),csv.reader(g),strict=True)):
                    if not all(agrees(v,r) for v,r in zip(row,ref,strict=True)):
                        raise ValueError(f'Unexpected {name} row {i+1}')
        out=ROOT/'recomputed'
        out.mkdir(exist_ok=True)
        for name in names:shutil.copyfile(actual/name,out/name)
        shutil.copytree(p/'raw',out/'from_runs',dirs_exist_ok=True)
        print(f'Validated {len(names)} derived files. Outputs in {out}.')
if __name__=='__main__':main()
