"""For every night frame, find its day twin: the nearest day frame by pose.

Twins exclude official db images (so a synthetic query is never a db image).
Stores the best twin overall, from the same date and from another date.
Output: outputs/twins/<scene>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from odn_common import ROOT, SCENES, load_frames, read_list, session_of, session_meta, centers_axes  # noqa

MAX_D, MAX_A = 1.0, 10.0  # metres, degrees
DEG_PER_M = 10.0          # score = dist + angle / DEG_PER_M


def main():
    out_dir = ROOT / "outputs/twins"
    out_dir.mkdir(parents=True, exist_ok=True)
    for scene in SCENES:
        frames = load_frames(scene)
        meta = session_meta(scene)
        db = set(read_list(scene, "db"))
        qn = set(read_list(scene, "query_night"))
        names = sorted(frames)
        night = [n for n in names if meta[session_of(n)]["night"]]
        day = [n for n in names if not meta[session_of(n)]["night"] and n not in db]
        Cn, An = centers_axes([frames[n]["T"] for n in night])
        Cd, Ad = centers_axes([frames[n]["T"] for n in day])
        dates_d = np.array([meta[session_of(n)]["date"] for n in day])
        tree = cKDTree(Cd)
        res = []
        for i, n in enumerate(night):
            idx = tree.query_ball_point(Cn[i], MAX_D)
            rec = dict(name=n, query=n in qn, date=meta[session_of(n)]["date"])
            if idx:
                idx = np.array(idx)
                d = np.linalg.norm(Cd[idx] - Cn[i], axis=1)
                a = np.degrees(np.arccos(np.clip(Ad[idx] @ An[i], -1, 1)))
                ok = a < MAX_A
                score = np.where(ok, d + a / DEG_PER_M, np.inf)
                for key, mask in [
                    ("twin", np.ones(len(idx), bool)),
                    ("twin_same_date", dates_d[idx] == rec["date"]),
                    ("twin_other_date", dates_d[idx] != rec["date"]),
                ]:
                    s = np.where(mask, score, np.inf)
                    j = int(np.argmin(s))
                    if np.isfinite(s[j]):
                        rec[key] = dict(name=day[idx[j]], d=float(d[j]), a=float(a[j]))
            res.append(rec)
        json.dump(res, open(out_dir / f"{scene}.json", "w"))
        q = [r for r in res if r["query"]]
        def cov(rs, k):
            return f"{sum(k in r for r in rs)}/{len(rs)}"
        print(
            f"{scene}: night frames {len(night)} (queries {len(q)}), day pool {len(day)} | "
            f"twin {cov(res,'twin')} q:{cov(q,'twin')} same-date q:{cov(q,'twin_same_date')} "
            f"other-date q:{cov(q,'twin_other_date')} | median d "
            f"{np.median([r['twin']['d'] for r in q if 'twin' in r]):.2f} m, a "
            f"{np.median([r['twin']['a'] for r in q if 'twin' in r]):.1f} deg"
        )


if __name__ == "__main__":
    main()
