"""Collect representative top-1 retrieval cases and frozen B2/B3 results."""
import csv
import hashlib
import itertools
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
B2 = ROOT / "outputs/b2"
B3 = ROOT / "outputs/b3"
sys.path.insert(0, str(ROOT / "code"))
from odn_common import SCENES, centers_axes, image_dir, load_frames, read_list, session_of

V = ("real", "cyclegan", "ip2p")
LABEL = dict(real="Real night", cyclegan="CycleGAN", ip2p="InstructPix2Pix")
PATTERNS = ("111","100","011","000","001")
TITLES = ("All three queries find a positive", "Only the real query finds a positive",
          "Both synthetic queries find a positive", "All three top results miss",
          "Only InstructPix2Pix finds a positive")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def csv_out(path, rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,rows[0]); w.writeheader();w.writerows(rows)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main():
    d=Path.cwd()
    figs=d/"figures"; imgs=d/"case_images"; tables=d/"tables"
    for folder in (figs,imgs,tables):
        folder.mkdir()
    eligible={r["pair_id"]:r for r in read(B2/"pair_eligibility.csv") if r["status"]=="included"}
    rows=defaultdict(dict)
    for r in read(B2/"per_query.csv"):
        if r["variant"] in V: rows[r["pair_id"]][r["variant"]]=r
    b3_ids={r["pair_id"] for r in read(B3/"matched_pairs.csv")}
    assert set(rows)==set(eligible)==b3_ids and len(rows)==2596
    top1={}
    with (B2/"top10.jsonl").open() as f:
        for line in f:
            r=json.loads(line); top1[r["pair_id"],r["variant"]]=r["top10"][0]
    patterns=defaultdict(list)
    for p,arms in rows.items():
        assert set(arms)==set(V)
        patterns["".join(arms[v]["hit_at_1"] for v in V)].append(p)
    csv_out(tables/"outcome_counts.csv",[dict(real_hit=k[0],cyclegan_hit=k[1],ip2p_hit=k[2],n=len(x)) for k,x in sorted(patterns.items())])
    # One case per pattern and site. Minimize distance to the within-pattern median in rank and twin offsets.
    # The choice is deterministic and does not use brightness, image appearance or retrieval score.
    best={}
    for pat in PATTERNS:
        members=sorted(patterns[pat])
        x=np.array([[*[np.log1p(int(rows[p][v]["first_positive_rank"])) for v in V],
                     float(eligible[p]["twin_distance_m"]),float(eligible[p]["twin_angle_deg"])] for p in members])
        med=np.median(x,axis=0); iqr=np.percentile(x,75,axis=0)-np.percentile(x,25,axis=0)
        costs=np.abs(x-med)@ (1/np.where(iqr>1e-8,iqr,1))
        for p,cost in zip(members,costs):
            key=pat,eligible[p]["site"]; best[key]=min(best.get(key,(np.inf,"")),(cost,p))
    opts=[(sum(best[pat,s][0] for pat,s in zip(PATTERNS,perm)),perm) for perm in itertools.permutations(SCENES)
          if all((pat,s) in best for pat,s in zip(PATTERNS,perm))]
    _,sites=min(opts)
    manifest=[]; caseinfo=[]
    for num,(pat,s,title) in enumerate(zip(PATTERNS,sites,TITLES),1):
        case=f"case_{num:02d}"; p=best[pat,s][1]; meta=eligible[p]
        imroot=image_dir(s); frames=load_frames(s); gallery=set(read_list(s,"db"))
        group=[]
        for v in V:
            r=rows[p][v]; top=top1[p,v]; gallery_id=top["gallery_id"]
            assert gallery_id in gallery and session_of(gallery_id)!=int(meta["twin_recording"])
            is_hit=bool(int(r["hit_at_1"])); assert bool(top["positive"])==is_hit and r["top1_gallery_id"]==gallery_id
            q=meta["query" if v=="real" else "twin"]
            C,A=centers_axes([frames[q]["T"],frames[gallery_id]["T"]])
            dist=float(np.linalg.norm(C[0]-C[1])); angle=float(np.degrees(np.arccos(np.clip(A[0]@A[1],-1,1))))
            assert (dist<5 and angle<30)==is_hit
            query=(imroot if v=="real" else ROOT/"outputs/synth"/v/s)/q
            rec=dict(case=case,title=title,pattern=pat,pattern_n=len(patterns[pat]),site=s,pair_id=p,twin=meta["twin"],
                     variant=v,query_path=str(query),top1_gallery_id=gallery_id,gallery_path=str(imroot/gallery_id),
                     hit_at_1=int(is_hit),first_positive_rank=int(r["first_positive_rank"]),top1_score=float(r["top1_score"]),
                     top1_distance_m=dist,top1_view_angle_deg=angle,twin_distance_m=float(meta["twin_distance_m"]),
                     twin_angle_deg=float(meta["twin_angle_deg"]))
            for role,f in (("query",query),("gallery",imroot/gallery_id)):
                name=f"{case}_{v}_{role}.jpg"
                with Image.open(f) as raw:
                    image=raw.convert("RGB").transpose(Image.Transpose.ROTATE_270)
                    image.thumbnail((960,960),Image.Resampling.LANCZOS)
                    image.save(imgs/name,quality=94,subsampling=0)
                rec[role+"_display"]="case_images/"+name;rec[role+"_sha256"]=digest(f)
            manifest.append(rec);group.append(rec)
        caseinfo.append(group)
        fig,ax=plt.subplots(2,3,figsize=(12.8,8.0),facecolor="white")
        fig.subplots_adjust(left=.085,right=.98,bottom=.09,top=.85,wspace=.09,hspace=.22)
        fig.suptitle(title+"  /  "+s.replace("-"," ").title(),fontsize=19,y=.975)
        for col,rec in enumerate(group):
            for row,role in enumerate(("query","gallery")):
                a=ax[row,col]; a.imshow(Image.open(rec[role+"_display"]));a.set_xticks([]);a.set_yticks([])
                for spine in a.spines.values(): spine.set_visible(False)
                if col==0: a.set_ylabel("Query" if row==0 else "Day top-1",fontsize=13)
            ax[0,col].set_title(LABEL[rec["variant"]],fontsize=14)
            status="Hit" if rec["hit_at_1"] else "Miss"
            ax[1,col].set_xlabel(f"{status}    {rec['top1_distance_m']:.1f} m, {rec['top1_view_angle_deg']:.1f}°    First positive #{rec['first_positive_rank']}",fontsize=10)
        fig.text(.5,.018,"Positive: distance < 5 m and viewing-axis difference < 30° in the shared gallery.",ha="center",fontsize=10)
        fig.savefig(figs/(case+".png"),dpi=180);plt.close(fig)
    csv_out(tables/"case_manifest.csv",manifest)
    (d/"case_data.json").write_text(json.dumps(caseinfo,indent=2))
    for origin,names in [(B2,["real_vs_synthetic.png","baseline_metrics.csv","paired_deltas.csv"]),
                         (B3,["noise_analysis.png","blur_analysis.png","viewpoint_analysis.png","factor_metrics.csv",
                               "factor_contrasts.csv","viewpoint_metrics.csv","viewpoint_high_minus_low.csv"])]:
        for n in names: shutil.copyfile(origin/n,(figs if n.endswith(".png") else tables)/n)
    (d/"README.txt").write_text(
        "B5 retrieval evidence for Oxford Day-and-Night\n\n"
        "B2 job 25836838 and B3 job 25837226 use the same 2,596 matched pairs. Results pool pairs from five sites. Recall@k counts a hit when any of the first k gallery frames meets both pose thresholds (<5 m and <30 degrees). Each pair excludes the source-day recording.\n\n"
        "Each case shows the real query and its two synthetic counterparts with their own actual top-1 daytime returns. The ranks, scores, pose offsets and original file hashes are in tables/case_manifest.csv. Only display rotation (90 degrees clockwise), proportional resizing and JPEG encoding were applied.\n\n"
        "Selection considered five three-arm top-1 patterns. Within each pattern, candidates were scored by the sum of IQR-scaled absolute deviations from the median of log(1+first-positive rank) for each query type and both real-to-twin pose offsets. Zero-IQR variables use scale 1. The assignment minimizes total cost across five distinct sites. Ties use sorted site assignments and pair IDs. This illustrative sample is balanced by outcome; tables/outcome_counts.csv gives full cohort frequencies.\n\n"
        "B3 uses one calibrated imaging setting per generator. The noise contrast fixes exposure, encoding and zero blur. The incremental blur contrast holds exposure, noise settings and encoding fixed. Viewpoint strata describe the real-to-twin translation and viewing-axis difference.\n")
    with zipfile.ZipFile(d/"B5_figures_and_data.zip","x",compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted([*figs.glob('*'),*imgs.glob('*'),*tables.glob('*'),d/'case_data.json',d/'README.txt',Path(__file__).resolve()]):
            z.write(f, f.name if f == Path(__file__).resolve() else f.relative_to(d))
    print("Selected cases", [(g[0]['site'],g[0]['pattern'],g[0]['pattern_n']) for g in caseinfo], flush=True)

if __name__=="__main__": main()
