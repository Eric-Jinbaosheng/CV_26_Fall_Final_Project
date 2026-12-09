"""Qwen-Image-2.1 synthetic night through a local vLLM-Omni server (vllm serve ... --omni
--step-execution): many concurrent /v1/images/edits requests, batched by the server across
denoising steps. Same inputs, prompt, seed scheme and output layout as gen_night.py --gen qwen:
upright day frame resized to --res, edited, resized back to the frame size and rotated back.
Usage: python qwen_vllm_client.py --port 8123 --scene keble-college --names list.txt [--shard 0/4]
"""
import argparse
import base64
import io
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from odn_common import ROOT, SCENES, image_dir  # noqa

QWEN_PROMPT = ("Turn this daytime photo into a realistic photo of the same place taken at night. Keep the "
               "exact same scene, buildings, objects and camera viewpoint. The scene is lit only by "
               "streetlights, lit windows and other artificial lights.")  # = gen_night.QWEN_PROMPT


def edit(port, im, seed, steps, res):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    for attempt in range(5):
        try:
            r = requests.post(f"http://127.0.0.1:{port}/v1/images/edits", timeout=1800,
                              files={"image": ("in.png", buf.getvalue(), "image/png")},
                              data={"prompt": QWEN_PROMPT, "size": f"{res}x{res}", "n": 1,
                                    "num_inference_steps": steps, "seed": seed, "output_format": "png"})
            r.raise_for_status()
            return Image.open(io.BytesIO(base64.b64decode(r.json()["data"][0]["b64_json"]))).convert("RGB")
        except Exception as e:  # noqa: BLE001
            if attempt == 4:
                raise
            print(f"retry {attempt}: {str(e)[:200]}", flush=True)
            time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--scene", required=True, choices=SCENES)
    ap.add_argument("--names", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--gen", default="qwen", help="output folder under outputs/synth/")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    names = [l.strip() for l in open(a.names) if l.strip()][k::n]
    if a.limit:
        names = names[:a.limit]
    src, dst = image_dir(a.scene), ROOT / f"outputs/synth/{a.gen}/{a.scene}"
    todo = [nm for nm in names if not (dst / nm).exists()]
    print(f"{a.gen} {a.scene}: {len(todo)}/{len(names)} to generate", flush=True)
    if not todo:
        return
    (dst / "camera-rgb").mkdir(parents=True, exist_ok=True)

    def one(nm):
        im = Image.open(src / nm).convert("RGB")
        W = im.size[0]
        up = im.rotate(-90).resize((a.res, a.res), Image.BICUBIC)
        o = edit(a.port, up, zlib.crc32(nm.encode()) % (2 ** 31), a.steps, a.res)
        if o.size != up.size:
            o = o.resize(up.size, Image.BICUBIC)
        tmp = dst / f"{nm}.tmp.jpg"
        o.resize((W, W), Image.BICUBIC).rotate(90).save(tmp, quality=95)
        tmp.rename(dst / nm)

    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.concurrency) as ex:
        for _ in ex.map(one, todo):
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"{a.scene}: {done}/{len(todo)}, {(time.time() - t0) / done:.2f} s/img", flush=True)


if __name__ == "__main__":
    main()
