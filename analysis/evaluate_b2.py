"""Re-score fixed ODN pairs using the existing E1 MegaLoc descriptors."""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code"))
from odn_common import SCENES, centers_axes, image_dir, imagelist, load_frames, read_list, session_of

VARIANTS = ("real", "day", "cyclegan", "ip2p")
KS = (1, 5, 10)
DIST_M, ANGLE_DEG = 5.0, 30.0
BOOTSTRAPS = 10000
SEED = 0


def write_csv(path, rows):
    with path.open("x", newline="") as fp:
        out = csv.DictWriter(fp, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def sha256(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def descriptors(path, names):
    with h5py.File(path, "r") as h5:
        vectors = np.stack([h5[n]["global_descriptor"][()] for n in names]).astype(np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all() or np.any(~vectors.any(axis=1)):
        raise ValueError(f"Invalid descriptors in {path}")
    return vectors


def duplicate_exclusions(image_root, sources, gallery, sessions):
    # Only equal-sized files can be byte-identical. Hash those candidates lazily.
    by_size = defaultdict(list)
    hashes = {}
    for i, name in enumerate(gallery):
        by_size[(image_root / name).stat().st_size].append(i)

    def digest(name):
        if name not in hashes:
            hashes[name] = sha256(image_root / name)
        return hashes[name]

    extra = {}
    for name in set(sources):
        matches = by_size[(image_root / name).stat().st_size]
        extra[name] = [i for i in matches if sessions[i] != session_of(name)
                       and digest(name) == digest(gallery[i])]
    return extra


def poses(frames, names):
    return centers_axes(np.stack([frames[n]["T"] for n in names]))


def positives(q_center, q_axis, centers, axes):
    distances = np.linalg.norm(centers - q_center, axis=1)
    angles = np.degrees(np.arccos(np.clip(axes @ q_axis, -1, 1)))
    return (distances < DIST_M) & (angles < ANGLE_DEG)


def evaluate_site(site, top_file, source_files):
    twist = PROJECT / "outputs/twins" / (site + ".json")
    pairs = [e for e in json.loads(twist.read_text()) if e["query"] and "twin" in e]
    real_names = [e["name"] for e in pairs]
    day_names = [e["twin"]["name"] for e in pairs]
    gallery = read_list(site, "db")
    if len(gallery) != len(set(gallery)) or len(real_names) != len(set(real_names)):
        raise ValueError(f"Duplicate gallery or real query ID in {site}")

    img_dir = image_dir(site)
    h5_dir = PROJECT / "outputs/e1" / site
    feature_paths = {v: h5_dir / f"gfeat-{v}.h5" for v in (*VARIANTS, "db")}
    watched = [twist, imagelist(site, "db"), img_dir / "transforms_opencv.json", *feature_paths.values()]
    before = {f: (f.stat().st_size, f.stat().st_mtime_ns) for f in watched}
    db = descriptors(feature_paths["db"], gallery)
    features = {v: descriptors(feature_paths[v], real_names if v == "real" else day_names)
                for v in VARIANTS}
    frames = load_frames(site)
    gc, ga = poses(frames, gallery)
    rc, ra = poses(frames, real_names)
    tc, ta = poses(frames, day_names)
    del frames
    sessions = np.asarray([session_of(n) for n in gallery])
    duplicates = duplicate_exclusions(img_dir, day_names, gallery, sessions)
    per_query, eligibility = [], []
    # Score a block at a time and restrict every variant to the exact same candidates.
    for start in range(0, len(pairs), 48):
        scores = {v: f[start:start + 48] @ db.T for v, f in features.items()}
        for j, row in enumerate(pairs[start:start + 48]):
            i = start + j
            q, twin = real_names[i], day_names[i]
            pair_id = f"{site}/{q}"
            valid = sessions != session_of(twin)
            valid[duplicates[twin]] = False
            ids = np.flatnonzero(valid)
            if any(gallery[k] == twin or sessions[k] == session_of(twin) for k in ids):
                raise AssertionError("Source session leaked into shared gallery")
            rp = positives(rc[i], ra[i], gc[ids], ga[ids])
            tp = positives(tc[i], ta[i], gc[ids], ga[ids])
            status = ("included" if rp.any() and tp.any() else
                      "no_positive_both" if not rp.any() and not tp.any() else
                      "no_positive_real" if not rp.any() else "no_positive_twin")
            meta = dict(pair_id=pair_id, site=site, recording=session_of(q), query=q,
                        twin=twin, twin_recording=session_of(twin),
                        twin_distance_m=row["twin"]["d"], twin_angle_deg=row["twin"]["a"],
                        gallery_count=len(gallery), candidate_count=len(ids),
                        extra_duplicate_exclusions=len(duplicates[twin]),
                        n_positive_real=int(rp.sum()), n_positive_twin=int(tp.sum()), status=status)
            eligibility.append(meta)
            if status != "included":
                continue
            for v in VARIANTS:
                pos = rp if v == "real" else tp
                sims = scores[v][j, ids]
                order = np.argsort(-sims, kind="stable")
                first = int(np.flatnonzero(pos[order])[0]) + 1
                rec = dict(pair_id=pair_id, site=site, recording=session_of(q), variant=v,
                           top1_gallery_id=gallery[ids[order[0]]], top1_score=float(sims[order[0]]),
                           first_positive_rank=first, **{f"hit_at_{k}": int(first <= k) for k in KS})
                per_query.append(rec)
                hits = [dict(gallery_id=gallery[ids[o]], score=float(sims[o]), positive=bool(pos[o]))
                        for o in order[:10]]
                top_file.write(json.dumps(dict(pair_id=pair_id, variant=v, top10=hits)) + "\n")
    for f, (size, mtime) in before.items():
        checksum = sha256(f)
        if (f.stat().st_size, f.stat().st_mtime_ns) != (size, mtime):
            raise RuntimeError(f"Input changed during read: {f}")
        source_files.append(dict(path=str(f), bytes=size, mtime_ns=mtime, sha256=checksum))
    print(site, Counter(r["status"] for r in eligibility), flush=True)
    return per_query, eligibility


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for site, rec in (("ALL", "ALL"), (r["site"], "ALL"), (r["site"], r["recording"])):
            groups[site, rec, r["variant"]].append(r)
    return [dict(site=s, recording=z, variant=v, n_queries=len(rr),
                 **{f"recall_at_{k}": 100 * sum(r[f"hit_at_{k}"] for r in rr) / len(rr) for k in KS})
            for (s, z, v), rr in groups.items()]


def paired_gaps(rows):
    # Fixed sites. Within each site resample recordings with replacement, preserving pairs.
    values = defaultdict(dict)
    for row in rows:
        values[row["pair_id"]][row["variant"]] = row
    labels = [(rows_by_v["real"]["site"], rows_by_v["real"]["recording"]) for rows_by_v in values.values()]
    clusters = sorted(set(labels))
    index = {c: i for i, c in enumerate(clusters)}
    counts = np.bincount([index[c] for c in labels])
    weights = np.zeros((BOOTSTRAPS, len(clusters)), dtype=int)
    rng = np.random.default_rng(SEED)
    for site in sorted({s for s, _ in clusters}):
        cols = [i for i, (s, _) in enumerate(clusters) if s == site]
        weights[:, cols] = rng.multinomial(len(cols), np.ones(len(cols)) / len(cols), size=BOOTSTRAPS)
    den = weights @ counts
    deltas = []
    for v in VARIANTS[1:]:
        totals = np.zeros((len(clusters), len(KS)), dtype=int)
        for c, group in zip(labels, values.values()):
            assert set(group) == set(VARIANTS)
            totals[index[c]] += [group[v][f"hit_at_{k}"] - group["real"][f"hit_at_{k}"] for k in KS]
        intervals = np.percentile(100 * (weights @ totals) / den[:, None], [2.5, 97.5], axis=0)
        for h, k in enumerate(KS):
            deltas.append(dict(variant=v, reference="real", k=k, n_pairs=int(counts.sum()),
                               n_recordings=len(clusters), delta_pp=100 * totals[:, h].sum() / counts.sum(),
                               ci_low_pp=intervals[0, h], ci_high_pp=intervals[1, h]))
    return deltas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="A fresh results directory")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    source_files, rows, pairs = [], [], []
    with (out / "top10.jsonl").open("x") as top_file:
        for site in SCENES:
            per_query, eligibility = evaluate_site(site, top_file, source_files)
            rows.extend(per_query)
            pairs.extend(eligibility)
    assert len(set(r["pair_id"] for r in pairs)) == len(pairs)
    included = sum(r["status"] == "included" for r in pairs)
    assert len(rows) == included * len(VARIANTS)
    metrics = summarize(rows)
    deltas = paired_gaps(rows)
    for name, data in (("baseline_metrics", metrics), ("per_query", rows), ("pair_eligibility", pairs),
                       ("paired_deltas", deltas), ("source_files", source_files)):
        write_csv(out / f"{name}.csv", data)
    settings = dict(slurm_job_id=os.environ.get("SLURM_JOB_ID"), model="pretrained MegaLoc, project E1 caches",
                    python=sys.version, numpy=np.__version__, h5py=h5py.__version__, variants=VARIANTS,
                    pose="real camera pose for real, source day pose for day and synthetic",
                    distance_m_strict=DIST_M, optical_axis_angle_deg_strict=ANGLE_DEG,
                    gallery="official day db of query site, minus twin recording and byte-identical copies of twin",
                    eligibility="legal positive for both real and twin in shared candidate gallery",
                    similarity="float32 dot product of original descriptors; ties broken by official gallery order",
                    aggregate="pooled over included matched pairs; recording keyed by site and night session",
                    bootstrap="paired recording cluster bootstrap stratified by site", bootstrap_seed=SEED,
                    bootstrap_replicates=BOOTSTRAPS, candidate_pairs=len(pairs), included=included,
                    unique_input_day_sources=len({(r["site"],r["twin"]) for r in pairs}),
                    exclusions=dict(Counter(r["status"] for r in pairs)), evaluator_sha256=sha256(Path(__file__)),
                    data_helper_sha256=sha256(PROJECT / "code/odn_common.py"))
    (out / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    pooled = [r for r in metrics if r["site"] == "ALL"]
    text = ["# B2 matched-gallery MegaLoc retrieval", "",
            f"Slurm job {settings['slurm_job_id']}. Evaluated {included:,} of {len(pairs):,} pairs across {len(SCENES)} sites.",
            "", "Each pair uses the same official daytime candidates for every variant, excluding the source recording and byte-identical copies of the source. Real and twin each need a positive within 5 m and 30 degrees of their own pose. Recall is pooled over eligible pairs.", "",
            "| Variant | Recall@1 (%) | Recall@5 (%) | Recall@10 (%) |", "|---|---:|---:|---:|"]
    for r in pooled:
        text.append("| " + r["variant"] + " | " + " | ".join(f"{r[f'recall_at_{k}']:.2f}" for k in KS) + " |")
    text.extend(["", "Paired differences use synthetic or day minus real. The 95% intervals resample night recordings within each site (10,000 replicates, seed 0).", ""])
    (out / "report.md").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)


if __name__ == "__main__":
    main()
