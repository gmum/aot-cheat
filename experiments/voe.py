"""Violation of expectation with the V-JEPA 2 predictor (figure aot_voe_laot_split_content_acc_vjepa2).

Surprise of a presentation: for context lengths c = 2..6 tubelets, the predictor sees the encoder tokens of the
first c tubelets (2c frames) and predicts the next H = 2 tubelets; surprise = mean |prediction - target| where the
target is the layer-normed encoder output on the full 16-frame clip. Averaged over c ("mean").
Every clip is scored as decoded and time-flipped; the guess is that the less surprising presentation plays
forward. Correct if the content-forward presentation is less surprising (ties count 0.5).

stages:
  run   per clip surprise -> RESULTS/voe/surprise/<set>_sXXofYY.csv (the clips of a set can be split over
        --n_shards jobs; shard i takes rows i, i + n_shards, ...)
  eval  accuracy + 95% clip-bootstrap CI per set -> RESULTS/voe/voe_summary.csv

usage: python experiments/voe.py [--stage all|run|eval] [--sets ...] [--shard i --n_shards k] [--limit N]
"""
import argparse, glob, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import *
from common.video_models import VJEPA2_REPO

CTX, H = [2, 3, 4, 5, 6], 2     # context lengths and prediction horizon, in tubelets (2 frames each)

p = argparse.ArgumentParser()
p.add_argument("--stage", default="all", choices=["all", "run", "eval"])
p.add_argument("--sets", default=",".join(EVAL_SETS))
p.add_argument("--out", default=str(RESULTS / "voe"))
p.add_argument("--shard", type=int, default=0)
p.add_argument("--n_shards", type=int, default=1)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--bs", type=int, default=8)
args = p.parse_args()


class VJepa2:
    """V-JEPA 2 ViT-L encoder + predictor, short side 292 -> centre crop 256 (16 x 16 patches per tubelet)"""
    pre = (("short", 292), 256, "bilinear", IN_MEAN, IN_STD, torch.float16)

    def __init__(self):
        import transformers as T
        self.m = T.VJEPA2Model.from_pretrained(VJEPA2_REPO, dtype=torch.float16).to("cuda", torch.float16).eval()
        self.S = (256 // 16) ** 2      # tokens per tubelet

    @torch.no_grad()
    def surprise(self, p_):
        """p_ (B, 16, 3, 256, 256) -> (B, len(CTX)) surprise per context length"""
        B, S = p_.shape[0], self.S
        tgt = F.layer_norm(self.m.encoder(pixel_values_videos=p_).last_hidden_state.float(), (1024,))
        out = []
        for c in CTX:
            ctx = self.m.encoder(pixel_values_videos=p_[:, :2 * c].contiguous()).last_hidden_state   # encode only the context frames
            cm = [torch.arange(c * S, device=p_.device).unsqueeze(0).repeat(B, 1)]
            tm = [torch.arange(c * S, (c + H) * S, device=p_.device).unsqueeze(0).repeat(B, 1)]
            pr = self.m.predictor(encoder_hidden_states=ctx, context_mask=cm, target_mask=tm).last_hidden_state.float()
            out.append((pr - tgt[:, c * S:(c + H) * S]).abs().mean((1, 2)))
        return torch.stack(out, 1)


def spath(s, shard, n):
    return f"{args.out}/surprise/{s}_s{shard:02d}of{n:02d}.csv"


def run(sets):
    net = None
    ensure_reencodes(sets, args.workers, args.limit or None)
    for s in sets:
        if os.path.exists(spath(s, args.shard, args.n_shards)):
            continue
        net = net or VJepa2()
        bs, wk = (2, 2) if s in BIG_SETS else (args.bs, args.workers)
        rows = set_rows(s)[:args.limit or None][args.shard::args.n_shards]
        res, skip, t0 = [], 0, time.time()
        for b in loader(rows, bs, wk):
            ok = [x for x in b if x["ok"]]
            skip += len(b) - len(ok)
            if not ok:
                continue
            xs = [torch.from_numpy(x["rgb"]).cuda(non_blocking=True) for x in ok]
            p_ = torch.stack([prep(x, *net.pre) for x in xs])
            sa = net.surprise(p_).cpu().numpy()                       # as decoded
            sf = net.surprise(p_.flip(1).contiguous()).cpu().numpy()  # time-flipped
            for x, a, f_ in zip(ok, sa, sf):
                res.append({"vid": x["row"]["vid"], "fwd": x["row"]["fwd"], "asis_mean": a.mean(), "flip_mean": f_.mean(),
                            **{f"asis_c{c}": v for c, v in zip(CTX, a)}, **{f"flip_c{c}": v for c, v in zip(CTX, f_)}})
        os.makedirs(os.path.dirname(spath(s, args.shard, args.n_shards)), exist_ok=True)
        pd.DataFrame(res).to_csv(spath(s, args.shard, args.n_shards), index=False)
        print(s, "shard", args.shard, "clips", len(rows) - skip, "skipped", skip, f"{time.time() - t0:.0f}s", flush=True)


def evaluate(sets):
    out = []
    for s in sets:
        found = sorted(glob.glob(f"{args.out}/surprise/{s}_s??of??.csv"))
        ns = {int(f[-6:-4]) for f in found}
        if len(ns) != 1 or len(found) != ns.pop():
            print("missing or mixed shards", s, found)
            continue
        g = pd.concat([pd.read_csv(f, dtype={"vid": str}) for f in found], ignore_index=True)
        a, fl, fwd = g["asis_mean"].values, g["flip_mean"].values, g.fwd.values.astype(bool)
        cf, cb = np.where(fwd, a, fl), np.where(fwd, fl, a)    # surprise of the content-forward / content-backward presentation
        hit = (cf < cb) + 0.5 * (cf == cb)
        lo, hi = boot_ci(hit)
        out.append({"model": "vjepa2", "set": s, "agg": "mean", "n": len(g), "acc": hit.mean(), "ci_lo": lo, "ci_hi": hi,
                    "mean_surprise_asis": a.mean(), "mean_surprise_flip": fl.mean()})
    df = pd.DataFrame(out)
    df.to_csv(f"{args.out}/voe_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    os.makedirs(args.out, exist_ok=True)
    sets = args.sets.split(",")
    if args.stage in ("all", "run"):
        run(sets)
    if args.stage in ("all", "eval"):
        evaluate(sets)
