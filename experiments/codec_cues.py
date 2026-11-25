"""Codec cues on Xiph (figure codec_cues_pair).

For every Xiph clip, codec and direction (content encoded forward / reversed), take the 16 uniformly sampled
display frames and record per frame:
  metadata cues   psnr, ssim (against the lossless frame with the same content), bytes (packet size), is_I (I-frame)
  pixel cues      grid4_x (periodicity), lap_var (Laplacian variance), band7 (high-band power), see common/data.py
Output: RESULTS/codec_cues/xiph_frames16.csv.gz, one row per (clip, codec, direction, sampled frame j).
The plot compares the sum of each cue over the second half of the 16 frames with the first half.

needs: datasets/make_encodes.py --groups xiph
usage: python experiments/codec_cues.py [--limit N clips] [--workers W] [--out DIR]
"""
import argparse, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import *

META = ["psnr", "ssim", "bytes", "is_I"]

p = argparse.ArgumentParser()
p.add_argument("--limit", type=int, default=0)
p.add_argument("--workers", type=int, default=16)
p.add_argument("--out", default=str(RESULTS / "codec_cues"))
args = p.parse_args()


def clip_rows(r):
    """all rows of one clip: 4 codecs x 2 directions x 16 sampled frames"""
    cv2.setNumThreads(1)
    s = xiph_seq(r["clip"], "fwd")
    h, w = cv2.imread(f"{s}/00001.png").shape[:2]
    ref = ref_y(s, r["n"], w, h)          # lossless luma in content order
    n = len(ref)
    idx = [int(i) for i in sample_idx(n)]
    base = {"clip": r["clip"], "film": r["film"], "n": n}
    rows = []
    for codec in CODECS:
        for d in ("fwd", "bwd"):
            path = xiph_enc_path(codec, r["clip"], d)
            ys, ts, m = {}, {}, 0
            with av.open(path) as cont:
                st = cont.streams.video[0]
                st.thread_type = "AUTO"
                for m, fr in enumerate(cont.decode(st), 1):
                    if m - 1 in idx:
                        ys[m - 1] = y_plane(fr)
                        ts[m - 1] = ptype(fr)
            sz = pkt_sizes(path)
            assert m == n == len(sz), (r["clip"], codec, d, m, n, len(sz))
            for j, i in enumerate(idx):
                ci = i if d == "fwd" else n - 1 - i     # display frame i of a reversed encode shows content frame n-1-i
                rows.append({**base, "codec": codec, "direction": d, "j": j, "disp_idx": i, "content_idx": ci, "ftype": ts[i], "is_I": float(ts[i] == "I"),
                             "bytes": float(sz[i]), "psnr": psnr(ys[i], ref[ci]), "ssim": ssim(ys[i], ref[ci]), **dict(zip(PIX, pixel_metrics(ys[i])))})
    return rows


if __name__ == "__main__":
    os.makedirs(args.out, exist_ok=True)
    c = xiph_clips()[:args.limit or None]
    t0 = time.time()
    rows = []
    with Pool(args.workers) as pool:
        for a in pool.imap_unordered(clip_rows, c.to_dict("records")):
            rows += a
    df = pd.DataFrame(rows).sort_values(["clip", "codec", "direction", "j"])
    df.to_csv(f"{args.out}/xiph_frames16.csv.gz", index=False)
    print("clips", len(c), "rows", len(df), round(time.time() - t0, 1), "s", flush=True)
    print(df.groupby(["codec", "direction"])[META].mean().round(3).to_string(), flush=True)
