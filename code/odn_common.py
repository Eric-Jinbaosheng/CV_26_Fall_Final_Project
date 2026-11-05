"""Shared helpers for ODN experiments: paths, image lists, GT poses, evaluation."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ODN = ROOT / "data/odn/aria"
SCENES = [
    "bodleian-library",
    "hb-allen-centre",
    "keble-college",
    "observatory-quarter",
    "oxford-robotics-institute",
]
SHORT = {
    "bodleian-library": "Bodleian",
    "hb-allen-centre": "HBAllen",
    "keble-college": "Keble",
    "observatory-quarter": "Observatory",
    "oxford-robotics-institute": "Robotics",
}
THRESH = [(0.25, 2.0), (0.5, 5.0), (1.0, 10.0)]


def image_dir(scene):
    d = ODN / scene / "ns_processed/multi/undistorted_all_valid"
    cands = sorted(p for p in d.glob("day_night_*") if p.is_dir())
    assert len(cands) == 1, cands
    return cands[0]


def imagelist(scene, split, with_intrinsics=False):
    suf = "_with_intrinsics" if with_intrinsics else ""
    return ODN / scene / f"visual_reloc/imagelists/{split}_imagelist{suf}.txt"


def read_list(scene, split):
    return [l.split()[0] for l in open(imagelist(scene, split)) if l.strip()]


def load_frames(scene):
    """All frames of the scene (day+night, 4 Hz) with cam_from_world 4x4 poses."""
    d = json.load(open(image_dir(scene) / "transforms_opencv.json"))
    out = {}
    for f in d["frames"]:
        out[f["file_path"]] = dict(
            T=np.array(f["transform_matrix"], dtype=np.float64), ts=f["timestamp"]
        )
    return out


def session_of(name):
    # camera-rgb/vrs05_412347291475.jpg -> 5
    return int(Path(name).name.split("_")[0][3:])


def session_meta(scene):
    """vrsNN index -> dict(night=bool, date='MM-DD'). Index = position in sorted MPS list."""
    import csv
    import os

    info = {r["vrs_name"]: r for r in csv.DictReader(open(ODN / "vrs_info.csv"))}
    m = ODN / scene / "mps/multi"
    allf = [f for f in os.listdir(m) if f.startswith("day_night") and f.endswith(".txt")][0]
    allv = sorted(l.strip() for l in open(m / allf) if l.strip())
    night = set(
        l.strip() for f in os.listdir(m) if f.startswith("night") and f.endswith(".txt") for l in open(m / f)
    )
    return {
        i: dict(night=v in night, date=info[os.path.basename(v)]["capture_time"][5:10], uuid=v)
        for i, v in enumerate(allv)
    }


def centers_axes(Ts):
    Ts = np.asarray(Ts)
    R = Ts[:, :3, :3]
    C = -np.einsum("nji,nj->ni", R, Ts[:, :3, 3])
    return C, R[:, 2, :]


def cam_center(T):
    R, t = T[:3, :3], T[:3, 3]
    return -R.T @ t


def pose_error(T_est, T_gt):
    """Translation error of camera centers (m) and rotation error (deg)."""
    dt = np.linalg.norm(cam_center(T_est) - cam_center(T_gt))
    R = T_est[:3, :3] @ T_gt[:3, :3].T
    cos = np.clip((np.trace(R) - 1) / 2, -1, 1)
    return dt, np.degrees(np.arccos(cos))


def qt_to_T(q, t):
    """COLMAP qvec (w,x,y,z) + tvec -> 4x4 cam_from_world."""
    w, x, y, z = q
    R = np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ]
    )
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def read_hloc_results(path):
    res = {}
    for l in open(path):
        p = l.split()
        if len(p) < 8:
            continue
        res[p[0]] = qt_to_T([float(v) for v in p[1:5]], [float(v) for v in p[5:8]])
    return res


def evaluate(results_path, scene, queries, frames=None):
    frames = frames or load_frames(scene)
    est = read_hloc_results(results_path)
    est = {**{"camera-rgb/" + k: v for k, v in est.items() if "/" not in k}, **est}
    errs = []
    for q in queries:
        if q not in est:
            errs.append((np.inf, np.inf))
        else:
            errs.append(pose_error(est[q], frames[q]["T"]))
    errs = np.array(errs)
    recalls = [
        100.0 * np.mean((errs[:, 0] < t) & (errs[:, 1] < r)) for t, r in THRESH
    ]
    return recalls, errs
