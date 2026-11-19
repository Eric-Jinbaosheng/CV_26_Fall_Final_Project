"""Verify the B2 CSVs against ranked candidate IDs and produce the course figure."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def session(name):
    return int(Path(name).name.split("_")[0][3:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    result = parser.parse_args().results
    cfg = json.loads((result / "config.json").read_text())
    pairs = {r["pair_id"]: r for r in read_csv(result / "pair_eligibility.csv")}
    included = {p for p, r in pairs.items() if int(r["n_positive_real"]) and int(r["n_positive_twin"])}
    assert len(pairs) == cfg["candidate_pairs"] and len(included) == cfg["included"]
    assert included == {p for p, r in pairs.items() if r["status"] == "included"}
    rows = read_csv(result / "per_query.csv")
    indexed = {(r["pair_id"], r["variant"]): r for r in rows}
    wanted = {(p, v) for p in included for v in cfg["variants"]}
    assert len(indexed) == len(rows) and set(indexed) == wanted
    counts = defaultdict(Counter)
    all_keys = set()
    with (result / "top10.jsonl").open() as fp:
        for line in fp:
            item = json.loads(line)
            key = (item["pair_id"], item["variant"])
            assert key not in all_keys
            all_keys.add(key)
            r, p = indexed[key], pairs[key[0]]
            hits = item["top10"]
            ids = [h["gallery_id"] for h in hits]
            assert len(set(ids)) == len(hits) == min(10, int(p["candidate_count"]))
            assert all(session(g) != int(p["twin_recording"]) for g in ids)
            scores = [h["score"] for h in hits]
            assert scores == sorted(scores, reverse=True)
            assert ids[0] == r["top1_gallery_id"] and math.isclose(scores[0], float(r["top1_score"]))
            rank = int(r["first_positive_rank"])
            assert rank > 0
            if rank <= len(hits):
                assert rank == next(i for i, h in enumerate(hits, start=1) if h["positive"])
            groups = [(s, z, r["variant"]) for s, z in (("ALL", "ALL"), (r["site"], "ALL"), (r["site"], r["recording"]))]
            for g in groups:
                counts[g]["n"] += 1
            for k in (1, 5, 10):
                correct = int(any(h["positive"] for h in hits[:k]))
                assert correct == int(r[f"hit_at_{k}"]) == int(rank <= k)
                for g in groups:
                    counts[g][k] += correct
    assert all_keys == wanted
    metrics = read_csv(result / "baseline_metrics.csv")
    assert len(metrics) == len(counts)
    for r in metrics:
        c = counts[r["site"], r["recording"], r["variant"]]
        assert c["n"] == int(r["n_queries"])
        for k in (1, 5, 10):
            assert math.isclose(100 * c[k] / c["n"], float(r[f"recall_at_{k}"]), abs_tol=1e-10)
    print("Verified",len(pairs),"candidate pairs,",len(included),"eligible pairs,",len(rows),
          "paired retrieval rows and",len(metrics),"aggregate rows against top-10 results.")
    print("Extra cross-recording byte-identical source exclusions:",
          sum(int(r["extra_duplicate_exclusions"]) for r in pairs.values()))
    for site in sorted({r["site"] for r in pairs.values()}):
        pool = [r for r in pairs.values() if r["site"] == site]
        print(site, sum(r["pair_id"] in included for r in pool), "/", len(pool))

    pooled = {r["variant"]: r for r in metrics if r["site"] == "ALL"}
    colors = ["#203751", "#a85018", "#25725d", "#889298"]
    variants = ["real", "cyclegan", "ip2p", "day"]
    labels = ["Real night", "CycleGAN", "InstructPix2Pix", "Day reference"]
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    x, width = np.arange(3), 0.19
    for i, (variant, label, color) in enumerate(zip(variants, labels, colors)):
        vals = [float(pooled[variant][f"recall_at_{k}"]) for k in (1, 5, 10)]
        bars = ax.bar(x + (i-1.5)*width, vals, width=width*0.92, color=color, label=label)
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, value+1, f"{value:.1f}", ha="center", fontsize=9)
    ax.set(xticks=x, xticklabels=["Recall@1", "Recall@5", "Recall@10"], ylim=(0, 103), ylabel="Recall (%)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_title(f"MegaLoc retrieval on a shared daytime gallery\n{len(included):,} matched pairs across five Oxford Day-and-Night sites", loc="left")
    ax.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5,-0.2), frameon=False)
    fig.savefig(result / "real_vs_synthetic.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
