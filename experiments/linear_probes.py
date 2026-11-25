"""Arrow-of-time linear probes (figures aot_probes_laot2x2_content_acc and the layer panels of vjepa2_layers_aot_attn).

A logistic-regression probe on frozen clip embeddings is trained on SSv2 (ssv2_train) to tell a clip shown
as decoded (label 1) from the same clip time-flipped (label 0). It is then applied to both presentations of every
evaluation clip. A presentation is correct if the probe calls it forward exactly when its content plays forward
(`fwd` of the set row), so a probe that only follows encoding order scores ~1 on *_fwd sets and ~0 on *_bwd sets.

stages:
  extract  16 frames per clip -> per-model embeddings, EMB/linear/<model>/<set>.pt
           {"vid": [...], "n": frame counts, "layers": {l: tensor}}, tensor (N, 2, 8, D) for video models
           (as decoded / flipped, 8 tubelets), (N, 16, D) for DINOv3, (N, 16, 3) pixel cues for "pixel"
  probe    "concat" probe (all time steps concatenated), L2 strength chosen on 10% held-out training clips,
           3 seeds (different held-out split), test accuracy = mean over seeds; 95% CI by clip bootstrap
           -> RESULTS/linear_probes/results_summary.csv

models / layers: pixel (3 pixel cues per frame), DINOv3 L24, Qwen3-VL L27, V-JEPA 2 L4, 8, ..., 24.

usage: python experiments/linear_probes.py [--stage all|extract|probe] [--models ...] [--sets ...] [--limit N]
"""
import argparse, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import *
from common.video_models import NETS, DEV

LAYERS = {"pixel": [0], "dinov3": [24], "vjepa2": [4, 8, 12, 16, 20, 24], "qwen3vl": [27]}
LAMS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]   # candidate L2 strengths

p = argparse.ArgumentParser()
p.add_argument("--stage", default="all", choices=["all", "extract", "probe"])
p.add_argument("--models", default="pixel,dinov3,vjepa2,qwen3vl")
p.add_argument("--sets", default=",".join([TRAIN_SET] + EVAL_SETS))
p.add_argument("--emb_dir", default=str(EMB / "linear"))
p.add_argument("--out", default=str(RESULTS / "linear_probes"))
p.add_argument("--limit", type=int, default=0)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--chunk", type=int, default=2000)
p.add_argument("--seeds", type=int, default=3)
args = p.parse_args()


# ---------------------------------------------------------------- extract
def pixel_clip(v):
    """(16, 3) pixel cues of the 16 sampled luma frames (computed in the data-loader workers)"""
    return np.stack([pixel_metrics(y) for y in v["y"]])


def emb_path(model, s):
    return f"{args.emb_dir}/{model}/{s}.pt"


def extract(names, models):
    """embed every set for every model that has no embedding file yet. Sets are processed in chunks of
    `--chunk` clips that are saved as they finish, so an interrupted run resumes."""
    nets = {}
    ensure_reencodes(names, args.workers, args.limit or None)
    for s in names:
        todo = [m for m in models if not os.path.exists(emb_path(m, s))]
        if not todo:
            continue
        for m in todo:
            if m != "pixel" and m not in nets:
                nets[m] = NETS[m](LAYERS[m])
        bs, wk = (2, 2) if s in BIG_SETS else (args.bs, args.workers)
        rows = set_rows(s)[:args.limit or None]
        chunks = [rows[i:i + args.chunk] for i in range(0, len(rows), args.chunk)]
        parts, t0 = [], time.time()
        for ci, ch in enumerate(chunks):
            part = f"{args.emb_dir}/.parts/{s}_{'+'.join(todo)}_c{ci:03d}.pt"
            parts.append(part)
            if os.path.exists(part):
                continue
            os.makedirs(os.path.dirname(part), exist_ok=True)
            vid, n, feats, skip = [], [], {m: {} for m in todo}, 0
            for b in loader(ch, bs, wk, pixel_clip if "pixel" in todo else None):
                ok = [x for x in b if x["ok"]]     # unreadable / too short clips are skipped
                skip += len(b) - len(ok)
                if not ok:
                    continue
                xs = [torch.from_numpy(x["rgb"]).to(DEV, non_blocking=True) for x in ok]
                for m in todo:
                    o = {0: torch.from_numpy(np.stack([x["extra"] for x in ok]))} if m == "pixel" else nets[m](xs)
                    for l, v in o.items():
                        feats[m].setdefault(l, []).append(v)
                vid += [x["row"]["vid"] for x in ok]
                n += [x["n"] for x in ok]
            torch.save({"vid": vid, "n": np.array(n), "skipped": skip, "feats": {m: {l: torch.cat(v) for l, v in d.items()} for m, d in feats.items()}}, part + ".tmp")
            os.replace(part + ".tmp", part)
            print(f"{s} chunk {ci + 1}/{len(chunks)} clips {len(vid)} skipped {skip} {time.time() - t0:.0f}s", flush=True)
        P = [torch.load(f, weights_only=False) for f in parts]
        for m in todo:
            os.makedirs(os.path.dirname(emb_path(m, s)), exist_ok=True)
            torch.save({"vid": sum([q["vid"] for q in P], []), "n": np.concatenate([q["n"] for q in P]),
                        "layers": {l: torch.cat([q["feats"][m][l] for q in P]) for l in P[0]["feats"][m]}}, emb_path(m, s) + ".tmp")
            os.replace(emb_path(m, s) + ".tmp", emb_path(m, s))
        for f in parts:
            os.remove(f)
        print("DONE", s, todo, "clips", sum(len(q["vid"]) for q in P), "skipped", sum(q["skipped"] for q in P), f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- probe
def load_emb(model, s):
    return torch.load(emb_path(model, s), weights_only=False)


def presentations(model, e, layer):
    """(as decoded, time-flipped) features of all clips, each (N, T, D)"""
    f = e["layers"][layer].float()
    if model == "pixel":
        # per-clip z-scored cues next to the raw cues
        z = (f - f.mean(1, keepdim=True)) / (f.std(1, keepdim=True) + 1e-6)
        a = torch.cat([z, f], -1)
        return a, a.flip(1)
    if model == "dinov3":
        return f, f.flip(1)                    # per-frame model: flipping = reversing the frame order
    return f[:, 0], f[:, 1]                    # video models were run on the flipped clip


def vec(x):
    """concat probe input: all time steps concatenated"""
    return x.reshape(len(x), -1)


def fit(X, y, lam, iters=300):
    """L2-regularised logistic regression with L-BFGS (full batch, on the GPU)"""
    w = torch.zeros(X.shape[1], device=DEV, requires_grad=True)
    b = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-10)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ w + b, y) + 0.5 * lam * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


def probe(models, evals):
    os.makedirs(args.out, exist_ok=True)
    summ, t0 = [], time.time()
    for model in models:
        tr = load_emb(model, TRAIN_SET)
        E = {s: load_emb(model, s) for s in evals}
        # content direction of every embedded clip, in embedding order
        FWD = {s: (lambda d: np.array([d[v] for v in E[s]["vid"]]))({r["vid"]: r["fwd"] for r in set_rows(s)}) for s in evals}
        for layer in LAYERS[model]:
            a, f = presentations(model, tr, layer)
            pe = {s: presentations(model, e, layer) for s, e in E.items()}
            X = torch.cat([vec(a), vec(f)]).to(DEV)
            n = len(a)
            y = torch.cat([torch.ones(n), torch.zeros(n)]).to(DEV)
            mu, sd = X.mean(0), X.std(0) + 1e-6       # standardise with training statistics
            X = (X - mu) / sd
            hits, meta = {}, []
            for seed in range(args.seeds):
                va = np.random.default_rng(seed).random(n) < 0.1     # held-out 10% of clips (both presentations)
                vi = torch.from_numpy(np.r_[va, va]).to(DEV)
                best, bacc = None, -1
                for lam in LAMS:
                    w, b = fit(X[~vi], y[~vi], lam)
                    acc = ((X[vi] @ w + b > 0).float() == y[vi]).float().mean().item()
                    if acc > bacc:
                        best, bacc = lam, acc
                w, b = fit(X[~vi], y[~vi], best)
                meta.append((best, bacc))
                for s, (ea, ef) in pe.items():
                    la = (((vec(ea).to(DEV) - mu) / sd) @ w + b).cpu().numpy()
                    lf = (((vec(ef).to(DEV) - mu) / sd) @ w + b).cpu().numpy()
                    # as decoded: correct if "forward" == content plays forward; flipped: the opposite
                    hits.setdefault(s, []).append(np.c_[(la > 0) == FWD[s], (lf > 0) == ~FWD[s]].astype(float))
                print(model, layer, seed, "lam", best, "val", round(bacc, 4), f"{time.time() - t0:.0f}s", flush=True)
            for s, hs in hits.items():
                h = np.mean(hs, 0)                 # (clips, 2) averaged over seeds
                lo, hi = boot_ci(h)
                summ.append({"model": model, "layer": layer, "probe": "concat", "set": s, "n": len(h), "acc": h.mean(), "ci_lo": lo, "ci_hi": hi,
                             "acc_asis": h[:, 0].mean(), "acc_flip": h[:, 1].mean(),
                             "acc_seed_sd": float(np.std([x.mean() for x in hs], ddof=1)) if len(hs) > 1 else 0.0,
                             "val_acc": float(np.mean([m[1] for m in meta])), "lams": "/".join(f"{m[0]:g}" for m in meta)})
            pd.DataFrame(summ).to_csv(f"{args.out}/results_summary.csv", index=False)
    df = pd.DataFrame(summ)
    pd.set_option("display.width", 250)
    print(df.pivot_table(index="set", columns=["model", "layer"], values="acc", sort=False).round(3).to_string())


if __name__ == "__main__":
    models, sets = args.models.split(","), args.sets.split(",")
    if args.stage in ("all", "extract"):
        extract(sets, models)
    if args.stage in ("all", "probe"):
        probe(models, [s for s in sets if s != TRAIN_SET])
