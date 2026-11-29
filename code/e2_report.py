"""E2/E3 summary: night (and day) R@k per test site and arm, mean ± sd over seeds."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from odn_common import ROOT, SCENES, SHORT  # noqa

ORDER = ["day_pretrained", "day", "ip2p", "ip2p_imgimg", "cyclegan", "cyclegan_imgblur", "cyclegan_imgexpo",
         "cyclegan_imgexpo+noise", "cyclegan_imgimg", "cyclegan_noown", "cyclegan_cov",
         "cyclegan_twin_other_date", "real_twin_other_date", "real", "real_masklight", "real_maskrand",
         "real_daysame", "real_dayother"]


def main(k="R@1"):
    R = defaultdict(lambda: defaultdict(list))
    for s in SCENES:
        for f in (ROOT / f"outputs/e2/{s}").glob("*/seed*/result.json"):
            arm = f.parent.parent.name
            if arm.startswith("smoke"):
                continue
            r = json.load(open(f))
            R[arm][s].append((r["query_night"][k], r["query_day"][k]))
    sites = [s for s in SCENES if any(s in R[a] for a in R)]
    print(f"night {k}: mean (sd, n seeds); last column = mean over sites with this arm")
    print(f"{'arm':26s}" + "".join(f"{SHORT[s]:>17s}" for s in sites) + f"{'mean':>8s}{'day':>7s}")
    for arm in ORDER + sorted(a for a in R if a not in ORDER):
        if arm not in R:
            continue
        cells, means, days = [], [], []
        for s in sites:
            v = R[arm].get(s)
            if not v:
                cells.append(f"{'-':>17s}")
                continue
            n = np.array([x[0] for x in v])
            means.append(n.mean())
            days += [x[1] for x in v]
            cells.append(f"{n.mean():8.1f} ({n.std():3.1f},{len(n)})")
        print(f"{arm:26s}" + "".join(cells) + f"{np.mean(means):8.1f}{np.mean(days):7.1f}")


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
