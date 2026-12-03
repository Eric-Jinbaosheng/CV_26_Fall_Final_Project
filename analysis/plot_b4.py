"""Verify all CSV metrics against the frozen B4 inputs and draw the presentation figure."""
import csv
import hashlib
import json
import math
import statistics
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

WORK = Path(__file__).resolve().parents[1] / "results/b4"
OUT = WORK
ARCHIVE = WORK / "b4_source_results.tar.gz"
SITES = {
    "bodleian-library": "Bodleian Library",
    "hb-allen-centre": "HB Allen Centre",
    "keble-college": "Keble College",
    "observatory-quarter": "Observatory Quarter",
    "oxford-robotics-institute": "Oxford Robotics Institute",
}
ARM = {"day":"Day-only", "real":"Real night", "cyclegan":"CycleGAN", "ip2p":"InstructPix2Pix", "turbo":"CycleGAN-Turbo"}
with (OUT / "finetune_metrics.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
expected = {(a,s,k) for a in ARM for s in SITES for k in range(3)}
assert len(rows) == len(expected) and {(r["training_arm"],r["held_out_site"],int(r["seed"])) for r in rows} == expected
with tarfile.open(ARCHIVE) as archive:
    assert {r["source_result"] for r in rows} == set(archive.getnames())
    for r in rows:
        raw = archive.extractfile(r["source_result"]).read()
        assert hashlib.sha256(raw).hexdigest() == r["source_sha256"]
        source = json.loads(raw)
        for group in ["night","day"]:
            for k in [1,5,10]:
                assert float(r[f"{group}_recall_at_{k}_pct"]) == source[f"query_{group}"][f"R@{k}"]

def recall(arm, rank=1, site=None):
    subset = [float(r[f"night_recall_at_{rank}_pct"]) for r in rows
              if r["training_arm"] == arm and (site is None or r["held_out_site"] == site)]
    assert len(subset) == (15 if site is None else 3)
    return statistics.mean(subset)

best = max(["cyclegan","ip2p","turbo"], key=recall)
delta = recall("real") - recall(best)
by_site = {site: recall("real",site=site) - recall(best,site=site) for site in SITES}
assert math.isclose(statistics.mean(by_site.values()),delta,abs_tol=1e-10)
order = sorted(ARM, key=recall, reverse=True)

ink, muted, teal, grey, rules = "#172B37", "#435760", "#087769", "#84949B", "#DCE4E5"
plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":ink, "axes.labelcolor":muted,
                     "xtick.color":muted, "ytick.color":ink, "figure.facecolor":"white"})
fig = plt.figure(figsize=(16,9), dpi=200)
fig.text(.047,.90,f"Real night training leads {ARM[best]} by {delta:.2f} points",fontsize=33,weight="bold")
fig.text(.049,.829,"MegaLoc retrieval on real night queries against a daytime gallery at each held-out Oxford site",
         fontsize=18,color=muted)
fig.add_artist(Line2D([.048,.952],[.776,.776],transform=fig.transFigure,color=rules,lw=1))
fig.text(.049,.710,"Recall@1 by training data",fontsize=22,weight="bold")
fig.text(.545,.710,"Real night advantage by test site",fontsize=21,weight="bold")

def panel(rect, xmax, ticks, unit):
    ax=fig.add_axes(rect)
    ax.set_xlim(0,xmax)
    ax.set_ylim(4.6,-.6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.set_xticks(ticks)
    ax.tick_params(axis="x",length=0,pad=8,labelsize=13)
    ax.tick_params(axis="y",length=0,pad=10,labelsize=15)
    ax.grid(axis="x",color=rules,linewidth=.8)
    ax.axvline(0,color="#A3B3B6",linewidth=1.1)
    ax.set_xlabel(unit,fontsize=14,labelpad=12)
    return ax

left=panel([.203,.255,.294,.38],65,[0,20,40,60],"Mean Recall@1 (%)")
left.set_yticks(range(5),[ARM[a] for a in order])
for i,a in enumerate(order):
    color=ink if a=="real" else (teal if a==best else grey)
    value=recall(a)
    left.barh(i,value,height=.46,color=color,zorder=3)
    left.text(value+1.0,i,f"{value:.2f}",va="center",fontsize=15,weight="bold" if a in ["real",best] else "normal",color=ink)

right=panel([.743,.255,.198,.38],10.4,[0,2,4,6,8,10],"Recall@1 difference (percentage points)")
right.set_yticks(range(5),list(SITES.values()))
for i,site in enumerate(SITES):
    v=by_site[site]
    right.hlines(i,0,v,color="#B0D9D2",lw=4,zorder=2)
    right.plot(v,i,"o",markersize=9,color=teal,zorder=3)
    right.text(v+.33,i,f"+{v:.2f}",fontsize=14,va="center",weight="bold",color=teal)

fig.add_artist(Line2D([.048,.952],[.15,.15],transform=fig.transFigure,color=rules,lw=1))
fig.text(.049,.096,"Each training group contains five held-out sites and three seeds per site. All 15 runs have equal weight.",
         fontsize=15,color=muted)
fig.text(.049,.047,f"Site differences compare three-seed means against {ARM[best]}, the strongest synthetic baseline on average.",
         fontsize=15,color=muted)
chart = OUT / "finetune_comparison.png"
fig.savefig(chart,facecolor="white")
plt.close(fig)
with Image.open(chart) as image:
    assert image.size == (3200,1800)
    image.thumbnail((1280,720))
    image.save(WORK/"preview.png")

report = [
    "# B4 fine-tuning comparison","",
    "The table consolidates 75 completed MegaLoc runs across five leave-one-site-out folds, three seeds (0–2), and five training arms. Each CSV row corresponds to one source result. Night and day Recall@1, Recall@5 and Recall@10 are percentages on a 0–100 scale. The chart uses the real night query split.",
    "", "| Training data | Night Recall@1 (%) | Night Recall@5 (%) | Night Recall@10 (%) |",
    "| --- | ---: | ---: | ---: |",
    *["| " + ARM[a] + " | " + " | ".join(f"{recall(a,k):.2f}" for k in [1,5,10]) + " |" for a in order],
    "",f"With equal weight per site and seed, real night training exceeds {ARM[best]} by {delta:.2f} Recall@1 percentage points. The site panel compares the same two arms throughout. Each site value averages seeds 0–2.",
    "", "## Source and verification", "",
    "The source paths in finetune_metrics.csv are relative to the experiment root. The b4_source_results.tar.gz snapshot contains the 75 original result.json files. Each CSV row records its source SHA-256 digest. All 450 exported recall measurements were checked against the source JSONs at their stored precision.",
    "", "The shared training settings were 1,500 steps, 32 places per batch, four images per place, 322-pixel resolution, a learning rate of 1e-5, and four trainable backbone blocks. The CSV retains the loader worker count from each run.",
    "", "This directory contains a reporting-only export. Training, checkpoints, scheduling and the ongoing Aria extension were outside this export. The PNG is 3,200 × 1,800 pixels (16:9).",
]
(WORK/"report.md").write_text("\n".join(report)+"\n")
print("\n".join(report[4:11]))
