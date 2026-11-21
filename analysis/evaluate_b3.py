"""Evaluate frozen B2 pairs with existing factor descriptors; CPU only."""
import argparse
import csv
import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
B2_RUN = PROJECT / "analysis"
B2 = PROJECT / "outputs/b2"
sys.path.insert(0, str(B2_RUN))
import evaluate_b2 as b2

GENERATORS = ("cyclegan", "ip2p")
LEVELS = ("", "+expo", "+expo+noise", "+img", "+blur")
K = np.array([1, 5, 10])
CONTRASTS = {
    "noise_at_fixed_exposure": ("+expo", "+expo+noise"),
    "blur_at_fixed_exposure_and_noise": ("+expo+noise", "+img"),
    "blur_plus_reencoding_vs_clean": ("", "+blur"),
    "combined_imaging_vs_clean": ("", "+img"),
}
BINS = {"translation_m": ("twin_distance_m", 1.), "view_axis_deg": ("twin_angle_deg", 10.)}
LABELS = {"cyclegan": "CycleGAN", "ip2p": "InstructPix2Pix", "real": "Real night"}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fingerprint(paths):
    return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}


def bin_label(i, limit):
    return f"[{i*limit/3:.4g}, {(i+1)*limit/3:.4g}{']' if i == 2 else ')'}"


def evaluate_site(site, rows, baseline, manifest, b2_hashes, writer):
    gallery_file = b2.imagelist(site, "db")
    img_dir = b2.image_dir(site)
    poses_file = img_dir / "transforms_opencv.json"
    db_file = PROJECT / "outputs/e1" / site / "gfeat-db.h5"
    variants = [g + level for g in GENERATORS for level in LEVELS]
    paths = {v: db_file.with_name("gfeat-" + v + ".h5") for v in variants}
    before = fingerprint([gallery_file, poses_file, db_file, *paths.values()])
    gallery = b2.read_list(site, "db")
    sources = [r["twin"] for r in rows]
    sessions = np.array([b2.session_of(name) for name in gallery])
    duplicates = b2.duplicate_exclusions(img_dir, sources, gallery, sessions)
    frames = b2.load_frames(site)
    gc, ga = b2.poses(frames, gallery)
    tc, ta = b2.poses(frames, sources)
    rc, ra = b2.poses(frames, [r["query"] for r in rows])
    del frames
    candidates, masks = [], []
    for i, r in enumerate(rows):
        valid = sessions != int(r["twin_recording"])
        valid[duplicates[r["twin"]]] = False
        ids = np.flatnonzero(valid)
        p = b2.positives(tc[i], ta[i], gc[ids], ga[ids])
        rp = b2.positives(rc[i], ra[i], gc[ids], ga[ids])
        assert (len(gallery), len(ids), len(duplicates[r["twin"]]), int(rp.sum()), int(p.sum())) == tuple(
            int(r[c]) for c in ("gallery_count","candidate_count","extra_duplicate_exclusions","n_positive_real","n_positive_twin"))
        assert p.any() and rp.any() and not np.any(sessions[ids] == int(r["twin_recording"]))
        candidates.append(ids)
        masks.append(p)
    db = b2.descriptors(db_file, gallery)
    result = {}
    for v, path in paths.items():
        descriptors = b2.descriptors(path, sources)
        first_ranks = []
        for start in range(0, len(rows), 48):
            scores = descriptors[start:start+48] @ db.T
            for j, scores_j in enumerate(scores):
                i = start + j
                ids, p = candidates[i], masks[i]
                order = np.argsort(-scores_j[ids], kind="stable")
                rank = int(np.flatnonzero(p[order])[0] + 1)
                first_ranks.append(rank)
                pair = rows[i]["pair_id"]
                top = order[:10]
                if v in GENERATORS:
                    old = baseline[pair, v]
                    assert old["top1_gallery_id"] == gallery[ids[top[0]]] and int(old["first_positive_rank"]) == rank
                writer.writerow((pair,site,rows[i]["recording"],v,rank, gallery[ids[top[0]]],
                                 " ".join(gallery[ids[z]] for z in top),
                                 "".join("1" if p[z] else "0" for z in top)))
        result[v] = np.asarray(first_ranks)
    for v in ("real","day"):
        result[v] = np.array([int(baseline[r["pair_id"], v]["first_positive_rank"]) for r in rows])
    for path, stat in before.items():
        digest = b2.sha256(path)
        if path in b2_hashes:
            assert digest == b2_hashes[path], f"B2 input differs: {path}"
        assert fingerprint([path])[path] == stat, f"Input changed: {path}"
        manifest.append(dict(path=str(path), size=stat[0], sha256=digest))
    print(site, len(rows), "pairs; gallery, positives and clean synthetic ranks verified", flush=True)
    return result


def rc_fields(vals):
    return {f"recall_at_{k}": float(v) for k, v in zip(K, vals)}


class PairedBootstrap:
    def __init__(self, rows):
        labels = [(r["site"],r["recording"]) for r in rows]
        clusters = sorted(set(labels))
        lookup = {c: i for i,c in enumerate(clusters)}
        self.index = np.array([lookup[c] for c in labels])
        self.weights = np.zeros((10000,len(clusters)), dtype=np.int64)
        rng = np.random.default_rng(0)
        for site in b2.SCENES:
            cols = [i for i,c in enumerate(clusters) if c[0] == site]
            self.weights[:,cols] = rng.multinomial(len(cols), np.full(len(cols),1/len(cols)),size=10000)

    def sample(self, delta_hits, select):
        idx = self.index[select]
        n = self.weights.shape[1]
        counts = np.bincount(idx, minlength=n)
        d = self.weights @ counts
        sums = np.zeros((n,3), dtype=int)
        np.add.at(sums, idx, delta_hits[select])
        means = np.full((len(d),3), np.nan)
        np.divide(100*(self.weights @ sums), d[:,None], out=means, where=d[:,None]>0)
        return means


def contrasts(groups, hits, site, scope, pairmask, boot, records):
    for name, g, a, b in groups:
        n = int(pairmask.sum())
        delta = hits[b] - hits[a]
        overall = delta[pairmask].mean(axis=0) * 100
        intervals = (np.nanpercentile(boot.sample(delta, pairmask),[2.5,97.5],axis=0)
                     if site == "ALL" else np.full((2,3),np.nan))
        for col,k in enumerate(K):
            records.append(dict(site=site, scope=scope, contrast=name, generator=g, before=a, after=b,
                                k=int(k), n_pairs=n, n_recordings=len(np.unique(boot.index[pairmask])),
                                before_pct=100*hits[a][pairmask,col].mean(),after_pct=100*hits[b][pairmask,col].mean(),
                                delta_pp=overall[col],ci_low_pp=intervals[0,col] if site=="ALL" else "",
                                ci_high_pp=intervals[1,col] if site=="ALL" else ""))


def plots(out, metrics, factors, view):
    colors = {"real":"#334155", "cyclegan":"#B35220", "ip2p":"#087A69"}
    all_r1 = {r["variant"]: r["recall_at_1"] for r in metrics if r["site"]=="ALL"}
    for kind,title,labels in [
        ("noise_at_fixed_exposure","Adding noise at fixed exposure",["Exposure only","Exposure + noise"]),
        ("blur_at_fixed_exposure_and_noise","Adding IMU blur at fixed exposure and noise",["Exposure + noise","Exposure + noise + blur"])]:
        fig, ax = plt.subplots(figsize=(7.1,4.3),layout="constrained")
        ax.axhline(all_r1["real"],color=colors["real"],ls="--",lw=1.4,label="Real night (B2)")
        for g in GENERATORS:
            r=next(r for r in factors if r["contrast"]==kind and r["site"]=="ALL" and r["generator"]==g and r["k"]==1)
            y=[r["before_pct"],r["after_pct"]]
            ax.plot([0,1],y,marker="o",lw=2.3,color=colors[g],label=LABELS[g])
            for x,y0 in enumerate(y):
                ax.annotate(f"{y0:.1f}",(x,y0),xytext=(-10 if x==0 else 10,4),textcoords="offset points",
                            ha="right" if x==0 else "left",color=colors[g])
        ax.set(xticks=[0,1],xticklabels=labels,xlim=(-.27,1.27),ylim=(0,100),ylabel="Recall@1 (%)")
        ax.set_title(f"{title}\n2,596 matched pairs",loc="left")
        ax.grid(axis="y",alpha=.2); ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="upper left",frameon=False)
        fig.savefig(out/("noise_analysis.png" if kind.startswith("noise") else "blur_analysis.png"),dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.25),sharey=True,layout="constrained")
    for ax,(dim,(_,limit)) in zip(axes,BINS.items()):
        ticks=[]
        for v in ("real",*GENERATORS):
            data=[r for r in view if r["site"]=="ALL" and r["dimension"]==dim and r["variant"]==v]
            ticks=[f"{r['bin']}\nn={r['n_pairs']:,}" for r in data]
            ax.plot(range(3),[r["recall_at_1"] for r in data],color=colors[v],marker="o",lw=2,label=LABELS[v])
        ax.set(xticks=range(3),xticklabels=ticks,ylim=(0,100),
               xlabel="Translation offset (m)" if dim=="translation_m" else "Viewing-axis difference (degrees)")
        ax.tick_params(axis="x",labelsize=8); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Recall@1 (%)"); axes[1].legend(loc="lower right",frameon=False)
    fig.suptitle("Retrieval by real-to-twin viewpoint offset",fontsize=14)
    fig.savefig(out/"viewpoint_analysis.png",dpi=180); plt.close(fig)


def main(out):
    out.mkdir(exist_ok=False)
    cfg = json.loads((B2/"config.json").read_text())
    assert b2.sha256(B2_RUN/"evaluate_b2.py")==cfg["evaluator_sha256"]
    assert b2.sha256(PROJECT/"code/odn_common.py")==cfg["data_helper_sha256"]
    b2_hashes={Path(r["path"]):r["sha256"] for r in read_csv(B2/"source_files.csv")}
    source=[]
    refs=[B2/"config.json",B2/"pair_eligibility.csv",B2/"per_query.csv",B2/"baseline_metrics.csv",B2_RUN/"evaluate_b2.py",
          PROJECT/"code/e1_probe.py",PROJECT/"code/degrade.py",PROJECT/"outputs/imaging_params.json"]
    for f in refs: source.append(dict(path=str(f),size=f.stat().st_size,sha256=b2.sha256(f)))
    rows = [r for r in read_csv(B2/"pair_eligibility.csv") if r["status"]=="included"]
    rows.sort(key=lambda r: b2.SCENES.index(r["site"]))
    ids={r["pair_id"] for r in rows}
    assert len(ids)==len(rows)==cfg["included"]==2596
    base={(r["pair_id"],r["variant"]):r for r in read_csv(B2/"per_query.csv")}
    assert set(base)=={(p,v) for p in ids for v in cfg["variants"]}
    dataset=defaultdict(list)
    with gzip.open(out/"per_query_factors.csv.gz","xt",newline="") as fp:
        wr=csv.writer(fp); wr.writerow(["pair_id","site","night_recording","variant","first_positive_rank","top1_gallery_id","top10_ids","top10_positive"])
        for s in b2.SCENES:
            part=evaluate_site(s,[r for r in rows if r["site"]==s],base,source,b2_hashes,wr)
            for v,a in part.items(): dataset[v].append(a)
    hits={v:(np.concatenate(parts)[:,None]<=K).astype(int) for v,parts in dataset.items()}
    site_names=np.array([r["site"] for r in rows]); sites=["ALL",*b2.SCENES]
    boot=PairedBootstrap(rows)
    metrics,factors,view,view_gaps,trend=[],[],[],[],[]
    contrasts_f=[(c,g,g+a,g+b) for g in GENERATORS for c,(a,b) in CONTRASTS.items()]
    compares=[("synthetic_minus_real",g,"real",g) for g in GENERATORS]
    for s in sites:
        mask=np.ones(len(rows),bool) if s=="ALL" else site_names==s
        for v,h in hits.items():
            metrics.append(dict(site=s,variant=v,n_pairs=int(mask.sum()),**rc_fields(100*h[mask].mean(axis=0))))
        contrasts(contrasts_f,hits,s,"all_pairs",mask,boot,factors)
        for dim,(key,limit) in BINS.items():
            x=np.array([float(r[key]) for r in rows])
            assert np.all((x>=0)&(x<=limit+1e-8))
            bins=np.searchsorted([limit/3,2*limit/3],x,side="right")
            assert sum(np.sum(mask&(bins==i)) for i in range(3))==mask.sum()
            for i in range(3):
                sub=mask&(bins==i); n=int(sub.sum()); label=bin_label(i,limit)
                if not n: continue
                for v,h in hits.items():
                    view.append(dict(site=s,dimension=dim,bin_id=i,bin=label,n_pairs=n,
                                     n_recordings=len(np.unique(boot.index[sub])),variant=v,**rc_fields(100*h[sub].mean(axis=0))))
                contrasts(compares,hits,s,dim+" "+label,sub,boot,view_gaps)
            if s=="ALL":
                lo=bins==0; hi=bins==2
                for g in GENERATORS:
                    d=hits[g]-hits["real"]; effect=100*(d[hi].mean(0)-d[lo].mean(0))
                    ci=np.nanpercentile(boot.sample(d,hi)-boot.sample(d,lo),[2.5,97.5],axis=0)
                    for j,k in enumerate(K):
                        trend.append(dict(dimension=dim,generator=g,k=k,n_low=int(lo.sum()),n_high=int(hi.sum()),
                                          high_minus_low_gap_pp=effect[j],ci_low_pp=ci[0,j],ci_high_pp=ci[1,j]))
    b2metrics={(r["site"],r["variant"]):r for r in read_csv(B2/"baseline_metrics.csv") if r["recording"]=="ALL"}
    for r in metrics:
        if (r["site"],r["variant"]) in b2metrics:
            ref=b2metrics[r["site"],r["variant"]]
            assert all(np.isclose(float(ref[f"recall_at_{k}"]),r[f"recall_at_{k}"]) for k in K)
    b2.write_csv(out/"factor_metrics.csv",metrics)
    b2.write_csv(out/"factor_contrasts.csv",factors)
    b2.write_csv(out/"viewpoint_metrics.csv",view)
    b2.write_csv(out/"viewpoint_gaps.csv",view_gaps)
    b2.write_csv(out/"viewpoint_high_minus_low.csv",trend)
    b2.write_csv(out/"source_files.csv",source)
    b2.write_csv(out/"matched_pairs.csv",rows)
    # Independent check from stored top-10 labels, with exact coverage and B2 source-session exclusions.
    checks={}
    by_id={r["pair_id"]:r for r in rows}
    with gzip.open(out/"per_query_factors.csv.gz","rt",newline="") as fp:
        seen=set()
        for r in csv.DictReader(fp):
            key=(r["pair_id"],r["variant"]); assert key not in seen; seen.add(key)
            names=r["top10_ids"].split(); pos=r["top10_positive"]
            assert len(names)==len(pos)==len(set(names))==10 and r["top1_gallery_id"]==names[0]
            assert all(b2.session_of(z)!=int(by_id[key[0]]["twin_recording"]) for z in names)
            top=np.array(["1" in pos[:k] for k in K],int)
            assert np.array_equal(top,int(r["first_positive_rank"])<=K)
            checks.setdefault((r["site"],key[1]),np.zeros(3,int))[:] += top
    assert len(seen)==len(rows)*10
    for r in metrics:
        if (r["site"],r["variant"]) in checks:
            assert np.allclose(100*checks[r["site"],r["variant"]]/r["n_pairs"],[r[f"recall_at_{k}"] for k in K])
    for f in refs:
        assert b2.sha256(f)==next(r["sha256"] for r in source if r["path"]==str(f))
    params=json.loads(refs[-1].read_text())
    config=dict(slurm_job_id=os.getenv("SLURM_JOB_ID"), baseline=str(B2),n_pairs=len(rows),n_recordings=len(set(boot.index)),
                model="E1 pretrained MegaLoc, B2 gallery and own-pose positives",contrasts=CONTRASTS,
                bootstrap="10,000 within-site night-recording cluster resamples, seed 0; fixed sites, percentile intervals",
                binning="Equal thirds of 0–1 m and 0–10 degrees, as in code/e1_viewpoint.py. Angles are between optical axes.",
                imaging={g:{k:params[g][k] for k in ("exposure","shot","read","jpeg_q")} for g in GENERATORS},
                evaluator_sha256=b2.sha256(Path(__file__)),verified_factor_rows=len(seen))
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    plots(out,metrics,factors,view)
    report=["# B3 imaging and viewpoint on the B2 matched gallery","",f"Slurm {config['slurm_job_id']} · 2,596 frozen pairs · five sites · 56 night recordings.",
            "", "The primary contrasts change one operation at a time at the existing calibrated setting. Noise is measured at fixed exposure, JPEG and zero blur. Blur is measured at fixed exposure, noise and JPEG. The clean-to-blur variant additionally changes JPEG processing. These caches support a single setting per generator.",
            "", "| Generator | Added operation | Before R@1 | After R@1 | Difference (pp) | Paired 95% CI (pp) |","|---|---|---:|---:|---:|---:|"]
    for r in factors:
        if r["site"]=="ALL" and r["k"]==1 and r["contrast"] in list(CONTRASTS)[:2]:
            report.append(f"| {LABELS[r['generator']]} | {r['contrast']} | {r['before_pct']:.2f}% | {r['after_pct']:.2f}% | {r['delta_pp']:+.2f} | [{r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}] |")
    report+=["","## Viewpoint strata","","The offset is between the real query and its source-day twin. These are descriptive groups. Each group uses identical pairs for all variants.","",
             "| Dimension | Bin | Pairs | Real R@1 | CycleGAN R@1 | InstructPix2Pix R@1 |","|---|---|---:|---:|---:|---:|"]
    for dim in BINS:
        for i in range(3):
            rr={r["variant"]:r for r in view if r["site"]=="ALL" and r["dimension"]==dim and r["bin_id"]==i}
            report.append(f"| {dim} | {rr['real']['bin']} | {rr['real']['n_pairs']} | "+" | ".join(f"{rr[v]['recall_at_1']:.2f}%" for v in ('real',*GENERATORS))+" |")
    report+=["","High-minus-low compares the synthetic–real gap between the largest and smallest offset bins using the same bootstrap draw for both. See viewpoint_high_minus_low.csv.",
             "",f"Validated all {len(seen):,} factor ranking rows against their saved top-10 and checked every clean synthetic rank and top-1 against B2. Per-site positive counts, gallery sizes, shared input hashes and all B2 baseline metrics matched.",""]
    (out/"report.md").write_text("\n".join(report)); print("\n".join(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True); main(p.parse_args().out)
