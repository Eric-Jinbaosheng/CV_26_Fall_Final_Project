"""E1: off-the-shelf retrieval probe on matched real / synthetic night queries (no training).

For every official night query that has a day twin, evaluate MegaLoc retrieval against the
official day db under several query conditions:
  real              real night query
  real_lightmask    real night, light sources masked        (illumination structure, removed)
  real_randmask     real night, area-matched random mask    (control)
  day               the day twin itself                     (upper bound)
  <gen>             generator(day twin)
  <gen>+img_<tag>   generator(day twin) + imaging degradation
Each twin-derived condition is scored with the full db and with the twin's own session removed
from the db ("sessout"), which removes near-duplicate neighbours that a real night query never has.

Usage: python e1_probe.py --scene hb-allen-centre --gens cyclegan ip2p
"""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from odn_common import (ROOT, SCENES, image_dir, read_list, load_frames, session_of,  # noqa
                        session_meta, centers_axes)
import degrade  # noqa
from hloc import extract_features  # noqa

POS_D, POS_A = 5.0, 30.0
IMG_PRESETS = {  # blur px @1408, shot, read (linear units)
    "b8": (8, 0, 0),
    "n": (0, 2e-3, 4e-3),
    "b8n": (8, 2e-3, 4e-3),
    "b16n2": (16, 6e-3, 8e-3),
}


def gfeats(conf_out_dir, img_root, names, tag):
    conf = dict(extract_features.confs["megaloc"])
    conf["output"] = f"gfeat-{tag}"
    p = extract_features.main(conf, Path(img_root), Path(conf_out_dir), image_list=names)
    with h5py.File(p, "r") as f:
        return np.stack([f[n]["global_descriptor"][()] for n in names]).astype(np.float32)


def _variant_job(args):
    src_root, dst_root, n, i, fn, seed = args
    o = Path(dst_root) / n
    if o.exists():
        return
    o.parent.mkdir(parents=True, exist_ok=True)
    img = np.asarray(Image.open(Path(src_root) / n).convert("RGB"))
    rng = np.random.default_rng(seed + i)
    Image.fromarray(fn(img, rng, n)).save(o, quality=100)


def make_variant(src_root, names, dst_root, fn, seed=0, procs=6):
    """fn(img, rng, name) -> img; must be picklable (module-level function or functools.partial)."""
    from multiprocessing import Pool
    jobs = [(str(src_root), str(dst_root), n, i, fn, seed) for i, n in enumerate(names)
            if not (Path(dst_root) / n).exists()]
    if jobs:
        with Pool(procs) as pool:
            pool.map(_variant_job, jobs, chunksize=4)
    return Path(dst_root)


def v_lightmask(im, rng, name):
    return degrade.apply_mask(im, degrade.light_mask(im))


def v_randmask(im, rng, name):
    return degrade.apply_mask(im, degrade.random_mask_like(degrade.light_mask(im), rng))


def v_bright(im, rng, name, gain):
    return degrade.brighten(im, gain)


def v_denoise(im, rng, name):
    return degrade.denoise(im)


def v_imaging(im, rng, name, kw, bvec):
    k = dict(kw)
    if k["blur_vec"] is None:
        k["blur_vec"] = bvec.get(name, (0.0, 0.0))
    return degrade.imaging_calibrated(im, rng, **k)


def recall(sim, q_T, db_T, valid=None, ks=(1, 5, 10)):
    Cq, Aq = centers_axes(q_T)
    Cd, Ad = centers_axes(db_T)
    dist = np.linalg.norm(Cq[:, None] - Cd[None], axis=-1)
    ang = np.degrees(np.arccos(np.clip(Aq @ Ad.T, -1, 1)))
    pos = (dist < POS_D) & (ang < POS_A)
    s = sim.copy()
    if valid is not None:
        s[~valid] = -np.inf
        pos = pos & valid
    order = np.argsort(-s, axis=1)
    hit = np.take_along_axis(pos, order, axis=1)
    first = np.where(hit.any(1), hit.argmax(1), 10 ** 6)
    has_pos = pos.any(1)
    return {f"R@{k}": float(100 * np.mean(first[has_pos] < k)) for k in ks}, first, has_pos


def imaging_kwargs(P):
    return {
        "blur": dict(blur_vec=None, exposure=1.0, shot=0, read=0, jpeg_q=P["jpeg_q"]),
        "expo": dict(blur_vec=(0, 0), exposure=P["exposure"], shot=0, read=0, jpeg_q=P["jpeg_q"]),
        "expo+noise": dict(blur_vec=(0, 0), exposure=P["exposure"], shot=P["shot"], read=P["read"],
                           jpeg_q=P["jpeg_q"]),
        "img": dict(blur_vec=None, exposure=P["exposure"], shot=P["shot"], read=P["read"],
                    jpeg_q=P["jpeg_q"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=SCENES)
    ap.add_argument("--gens", nargs="*", default=["cyclegan"])
    ap.add_argument("--imaging", nargs="*", default=["blur", "expo", "expo+noise", "img"])
    ap.add_argument("--variants_only", action="store_true",
                    help="only write the degraded synthetic variants (CPU; run with CUDA_VISIBLE_DEVICES='')")
    args = ap.parse_args()
    scene = args.scene
    out = ROOT / f"outputs/e1/{scene}"
    out.mkdir(parents=True, exist_ok=True)
    frames = load_frames(scene)
    meta = session_meta(scene)
    src = image_dir(scene)

    tw = [r for r in json.load(open(ROOT / f"outputs/twins/{scene}.json")) if r["query"] and "twin" in r]
    qn = [r["name"] for r in tw]
    tn = [r["twin"]["name"] for r in tw]
    db = read_list(scene, "db")
    db_T = np.stack([frames[n]["T"] for n in db])
    q_T = np.stack([frames[n]["T"] for n in qn])
    t_T = np.stack([frames[n]["T"] for n in tn])
    db_sess = np.array([session_of(n) for n in db])
    t_sess = np.array([session_of(n) for n in tn])
    sessout = db_sess[None, :] != t_sess[:, None]
    same_date = np.array(["twin_same_date" in r and r["twin_same_date"]["name"] == r["twin"]["name"] for r in tw])

    if args.variants_only:
        params = json.load(open(ROOT / "outputs/imaging_params.json"))
        blur = json.load(open(ROOT / f"outputs/imu_blur/{scene}.json"))
        bvec = {t: blur.get(q, [0.0, 0.0])[:2] for q, t in zip(qn, tn)}
        for g in args.gens:
            if g not in params:
                continue
            P = params[g]
            for tag in args.imaging:
                kw = imaging_kwargs(P)[tag]
                make_variant(ROOT / f"outputs/synth/{g}/{scene}", tn, ROOT / f"outputs/deg/{g}+{tag}/{scene}",
                             partial(v_imaging, kw=kw, bvec=bvec))
        print(f"{scene}: variants written", flush=True)
        return
    D = gfeats(out, src, db, "db")
    results, ranks = {}, {}

    def score(cond, Q, T, twin_derived):
        sim = Q @ D.T
        r, first, hp = recall(sim, T, db_T)
        results[cond] = r
        ranks[cond] = first.tolist()
        if twin_derived:
            r2, first2, _ = recall(sim, T, db_T, valid=sessout)
            results[cond + "|sessout"] = r2
            ranks[cond + "|sessout"] = first2.tolist()
        print(f"{scene} {cond:28s} " + " ".join(f"{k}={v:5.1f}" for k, v in r.items())
              + ("" if not twin_derived else "  | sessout " +
                 " ".join(f"{k}={v:5.1f}" for k, v in results[cond + '|sessout'].items())), flush=True)

    # real night and illumination-structure interventions
    score("real", gfeats(out, src, qn, "real"), q_T, False)
    lm = make_variant(src, qn, ROOT / f"outputs/deg/real_lightmask/{scene}", v_lightmask)
    score("real_lightmask", gfeats(out, lm, qn, "real_lightmask"), q_T, False)
    rm = make_variant(src, qn, ROOT / f"outputs/deg/real_randmask/{scene}", v_randmask)
    score("real_randmask", gfeats(out, rm, qn, "real_randmask"), q_T, False)

    # imaging removed from real night: undo the fitted exposure (gain = 1 / day-exposure), denoise
    params = json.load(open(ROOT / "outputs/imaging_params.json"))
    gain = 1.0 / params["day"]["exposure"]
    br = make_variant(src, qn, ROOT / f"outputs/deg/real_bright/{scene}", partial(v_bright, gain=gain))
    score("real_bright", gfeats(out, br, qn, "real_bright"), q_T, False)
    bd = make_variant(br, qn, ROOT / f"outputs/deg/real_bright_dn/{scene}", v_denoise)
    score("real_bright_dn", gfeats(out, bd, qn, "real_bright_dn"), q_T, False)

    # day twin and synthetic twins, with the calibrated imaging factor and its parts
    blur = json.load(open(ROOT / f"outputs/imu_blur/{scene}.json"))
    bvec = {t: blur.get(q, [0.0, 0.0])[:2] for q, t in zip(qn, tn)}
    print(f"IMU blur available for {sum(q in blur for q in qn)}/{len(qn)} queries", flush=True)
    for g in ["day"] + args.gens:
        groot = src if g == "day" else ROOT / f"outputs/synth/{g}/{scene}"
        if not all((groot / n).exists() for n in tn):
            print(f"skip {g}: synthetic images missing")
            continue
        score(g, gfeats(out, groot, tn, g), t_T, True)
        if g not in params:
            continue
        P = params[g]
        variants = imaging_kwargs(P)
        for tag in args.imaging:
            kw = variants[tag]
            vroot = ROOT / f"outputs/deg/{g}+{tag}/{scene}"

            make_variant(groot, tn, vroot, partial(v_imaging, kw=kw, bvec=bvec))
            score(f"{g}+{tag}", gfeats(out, vroot, tn, f"{g}+{tag}"), t_T, True)

    json.dump(dict(scene=scene, n=len(qn), results=results, ranks=ranks,
                   query=qn, twin=tn, same_date=same_date.tolist(),
                   q_sess=[session_of(n) for n in qn], t_sess=t_sess.tolist()),
              open(out / "e1.json", "w"))


if __name__ == "__main__":
    main()
