"""All re-encoded data, written to data/encoded/ (existing files are skipped, so the script can be resumed).

groups (--groups, comma separated):
  ssv2       SSv2 5k validation clips, two-pass VP9 at the original bit rate, forward and reversed  -> ssv2_vp9/{fwd,bwd}/
  aot        AoT-PPB videos, H.264, forward and reversed                                              -> aot_h264/{fwd,bwd}/
  coco       COCOCHAOS PNG clips, H.264 CRF 23 / CRF 35, H.265, VP9, forward and reversed             -> cocochaos/{codec,rev_codec}/
  aotcf      AoT-CF JPG bursts -> upright PNGs, short side 324 (aot_cf_png/), then H.264 fwd / reversed -> aot_cf/{h264,rev_h264}/
  xiph       Xiph clips, the 4 codecs, forward and reversed content (reversed = PNGs in reverse order) -> xiph/<codec>/<clip>_{fwd,bwd}
  xiph_chop  Xiph clips, the 4 codecs, forward, starting at each of the 16 sampled frames (k = 0..15)  -> xiph_chop/<codec>/<clip>_kXX
             (k = 0 is the full forward encode, copied from xiph/)

COCOCHAOS, AoT-CF and the reversed clip sets encode at 24 fps with ffmpeg's `reverse` filter; Xiph encodes read the
PNG sequence in the wanted order instead. Settings: common/data.py (ENCODE, SSV2_VP9).

usage: python datasets/make_encodes.py [--groups ...] [--limit N (first N clips per set, for checks)] [--workers W]
"""
import argparse, glob, os, shutil, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import *

GROUPS = ["ssv2", "aot", "coco", "aotcf", "xiph", "xiph_chop"]
p = argparse.ArgumentParser()
p.add_argument("--groups", default=",".join(GROUPS))
p.add_argument("--limit", type=int, default=0)
p.add_argument("--workers", type=int, default=16)
args = p.parse_args()
LIM = args.limit or None
AOTCF_SHORT, AOTCF_LONG = 324, 432     # AoT-CF frames (4:3) are resized to 324 x 432 before encoding


# ---------------------------------------------------------------- AoT-CF: JPG -> PNG
def aotcf_png(shot):
    """resize the JPG frames of a shot (cv2 applies the EXIF orientation) to PNGs 00001.png, 00002.png, ..."""
    src = sorted(glob.glob(f"{AOT_CF}/{shot}/*.[jJ][pP][gG]"))
    d = f"{ENC}/aot_cf_png/{shot}"
    if os.path.isdir(d) and len(glob.glob(f"{d}/*.png")) == len(src):
        return
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for i, f in enumerate(src, 1):
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        size = (AOTCF_SHORT, AOTCF_LONG) if h > w else (AOTCF_LONG, AOTCF_SHORT)   # cv2 size = (width, height)
        assert w * size[1] == h * size[0], (f, w, h)
        cv2.imwrite(f"{tmp}/{i:05d}.png", cv2.resize(im, size, interpolation=cv2.INTER_AREA))
    shutil.rmtree(d, ignore_errors=True)
    os.replace(tmp, d)


# ---------------------------------------------------------------- Xiph
def xiph_encode(job):
    """(codec, clip, d, start): encode the PNG sequence of `clip` in direction d from frame index `start` (0-based)"""
    codec, clip, d, start = job
    out = xiph_enc_path(codec, clip, d) if start is None else xiph_chop_path(codec, clip, start[0])
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp." + EXT[codec]
    if start is None:
        cmd = FF + ["-framerate", str(FPS), "-i", f"{xiph_seq(clip, d)}/%05d.png"] + ENCODE[codec] + [tmp]
    else:
        k, o = start
        full = xiph_enc_path(codec, clip, "fwd")
        if k == 0:
            # starting at the first frame is the full forward encode
            assert os.path.exists(full), f"run the xiph group first: {full}"
            shutil.copyfile(full, tmp)
            os.replace(tmp, out)
            return
        cmd = FF + ["-framerate", str(FPS), "-start_number", str(o + 1), "-i", f"{xiph_seq(clip)}/%05d.png"] + ENCODE[codec] + [tmp]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)


def run_pool(fn, jobs):
    t0 = time.time()
    with Pool(args.workers) as pool:
        list(pool.imap_unordered(fn, jobs))
    print(fn.__name__, len(jobs), "jobs", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    groups = args.groups.split(",")
    if "ssv2" in groups:
        ensure_reencodes(["ssv2_5k_vp9_fwd", "ssv2_5k_vp9_bwd"], args.workers, LIM)
    if "aot" in groups:
        ensure_reencodes(["aot_h264_fwd", "aot_h264_bwd"], args.workers, LIM)
    if "coco" in groups:
        ensure_reencodes([f"coco_{c}_{d}" for c in CODECS for d in ("fwd", "bwd")], args.workers, LIM)
    if "aotcf" in groups:
        run_pool(aotcf_png, aotcf_shots()[:LIM])
        ensure_reencodes(["aotcf_h264_fwd", "aotcf_h264_bwd"], args.workers, LIM)
    xc = xiph_clips()[:LIM]
    if "xiph" in groups or "xiph_chop" in groups:
        for clip in xc["clip"]:
            xiph_seq(clip, "bwd")   # build the reversed symlink sequences before the workers start
    if "xiph" in groups:
        run_pool(xiph_encode, [(codec, clip, d, None) for codec in CODECS for clip in xc["clip"] for d in ("fwd", "bwd")])
    if "xiph_chop" in groups:
        jobs = [(codec, r["clip"], "fwd", (k, int(sample_idx(r["n"])[k]))) for codec in CODECS for r in xc.to_dict("records") for k in range(NF)]
        jobs.sort(key=lambda j: j[0] != "vp9")   # start the slow VP9 encodes first (order does not affect outputs)
        run_pool(xiph_encode, jobs)
