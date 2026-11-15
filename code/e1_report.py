"""Aggregate E1 over scenes: R@k per condition and paired gap to `real`, with 95% CIs from a
cluster bootstrap over night recordings (sessions), pooled across scenes."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from odn_common import ROOT, SCENES, SHORT  # noqa


def main(k=1, B=2000):
    data = {}
    for s in SCENES:
        p = ROOT / f"outputs/e1/{s}/e1.json"
        if p.exists():
            data[s] = json.load(open(p))
    conds = [c for c in next(iter(data.values()))["ranks"]]
    rows = []
    # cluster ids: (scene, night session) of the real query
    cl, R = [], {c: [] for c in conds}
    for s, d in data.items():
        cl += [f"{s}:{q}" for q in d["q_sess"]]
        for c in conds:
            R[c] += d["ranks"].get(c, [np.nan] * d["n"])
    cl = np.array(cl)
    hit = {c: (np.array(R[c], float) < k).astype(float) for c in conds}
    uc = np.unique(cl)
    idx = {u: np.where(cl == u)[0] for u in uc}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([idx[u] for u in rng.choice(uc, len(uc))]) for _ in range(B)]
    print(f"queries {len(cl)}, clusters {len(uc)}; R@{k} (%), gap = cond - real")
    print(f"{'condition':30s} " + " ".join(f"{SHORT[s][:8]:>8s}" for s in data) + f" {'all':>6s} {'gap [95% CI]':>22s}")
    off = 0
    for c in conds:
        per = []
        off = 0
        for s, d in data.items():
            h = hit[c][off:off + d["n"]]
            per.append(100 * np.nanmean(h))
            off += d["n"]
        allv = 100 * np.nanmean(hit[c])
        g = [100 * (np.nanmean(hit[c][b]) - np.nanmean(hit["real"][b])) for b in boots]
        lo, hi = np.percentile(g, [2.5, 97.5])
        print(f"{c:30s} " + " ".join(f"{v:8.1f}" for v in per) +
              f" {allv:6.1f} {allv - 100 * np.nanmean(hit['real']):+6.1f} [{lo:+5.1f},{hi:+5.1f}]")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)


def strata(k=1):
    """R@k of real vs twin-derived conditions, split by twin date (same evening vs other date)
    and by the real query's IMU motion blur (<= 3 px vs > 6 px at 1408 px)."""
    rows = {}
    for s in SCENES:
        p = ROOT / f"outputs/e1/{s}/e1.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        blur = json.load(open(ROOT / f"outputs/imu_blur/{s}.json"))
        L = np.array([np.hypot(*blur[q][:2]) if q in blur else np.nan for q in d["query"]])
        sd = np.array(d["same_date"])
        for c, r in d["ranks"].items():
            rows.setdefault(c, []).append((np.array(r) < k, sd, L))
    for name, sel in [("same-date twin", lambda sd, L: sd), ("other-date twin", lambda sd, L: ~sd),
                      ("blur<=3px", lambda sd, L: L <= 3), ("blur>6px", lambda sd, L: L > 6)]:
        out = []
        for c in ["real", "day|sessout", "cyclegan|sessout", "cyclegan+img|sessout", "ip2p+img|sessout"]:
            if c not in rows:
                continue
            h = np.concatenate([x[0][sel(x[1], x[2])] for x in rows[c]])
            out.append(f"{c}={100 * h.mean():.1f}")
        print(f"{name:16s} n={len(h):5d} " + "  ".join(out))


if __name__ == "__main__" and len(sys.argv) > 2:
    strata(int(sys.argv[1]))
