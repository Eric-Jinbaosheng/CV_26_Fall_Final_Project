"""Small generated HDF5 test. No project data or GPU is used."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import h5py
import numpy as np
from rescore_features import SITES, CONDITIONS, BASE

def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def fixture(root, site):
    img = root/'data/odn/aria'/site/'ns_processed/multi/undistorted_all_valid/day_night_test'
    d = 'camera-rgb/'
    query, twin, empty, t2 = [d + name for name in
                             ('vrs00_q.jpg','vrs01_t.jpg','vrs00_e.jpg','vrs01_u.jpg')]
    gallery = [d+name for name in ('vrs01_0.jpg','vrs02_1.jpg','vrs03_2.jpg','vrs04_3.jpg')]
    save(img/twin, 'copy')
    save(img/t2, 'second source')
    for filename, text in zip(gallery, ('same session','copy','valid','distractor')):
        save(img/filename, text)
    frames=[]
    for filename in [query,twin,empty,t2,*gallery]:
        pose = np.eye(4)
        if filename in (empty,t2):pose[0,3]=25
        if filename == gallery[-1]:pose[0,3]=10
        frames.append(dict(file_path=filename,timestamp=0,transform_matrix=pose.tolist()))
    save(img/'transforms_opencv.json', json.dumps(dict(frames=frames)))
    save(root/'data/odn/aria'/site/'visual_reloc/imagelists/db_imagelist.txt','\n'.join(gallery))
    save(root/'outputs/twins'/f'{site}.json',json.dumps([
        dict(query=True,name=q,twin=dict(name=t,d=0.,a=0.))
        for q,t in [(query,twin),(empty,t2)]]))
    out = root/'outputs/e1'/site
    out.mkdir(parents=True)
    for v in ['db', *CONDITIONS]:
        with h5py.File(out/f'gfeat-{v}.h5', 'w') as f:
            entries = (zip(gallery, ([1,1],[1,1],[1,0],[0,1])) if v == 'db' else
                       [(n, [0,1] if v=='real' else [1,0]) for n in
                        ((query,empty) if v=='real' else (twin,t2))])
            for n, vec in entries:
                f.create_dataset(n+'/global_descriptor', data=np.array(vec, dtype=np.float16))


def main():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for site in SITES:
            fixture(root, site)
        out = root/'matched'
        cmd = [sys.executable, str(BASE/'pipeline/rescore_features.py'), '--root', str(root), '--out', str(out)]
        subprocess.run(cmd,check=True,capture_output=True,text=True)
        with (out/'per_query.csv').open() as f: results = list(csv.DictReader(f))
        with (out/'pair_eligibility.csv').open() as f: pairs = list(csv.DictReader(f))
        assert len(results) == len(SITES)*len(CONDITIONS) == 100
        assert all(int(r['first_positive_rank']) == (2 if r['variant']=='real' else 1) for r in results)
        assert sum(p['status']=='no_positive_both' for p in pairs)==5
        assert all(p['candidate_count']=='2' and p['extra_duplicate_exclusions']=='1'
                   for p in pairs if p['status']=='included')
        assert subprocess.run(cmd,capture_output=True).returncode!=0
        print('Passed: query pose, session and duplicate exclusion, rank, missing positives and existing-output guard.')

if __name__ == '__main__':
    main()
