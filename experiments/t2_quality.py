"""Can frozen frame embeddings tell apart encoded versions of the SAME frame by quality? (figure t2q_last_v2)

Versions of a frame: for study frame j (sampled frames 7..15 of a Xiph clip) we take it from the 8 chop-encodes
that start at sampled frame k = j-7..j (datasets/make_encodes.py --groups xiph_chop). The versions show identical
content but sit at a different distance (steps = j - k) from the encode's first, I, frame, so their quality differs.

stages:
  frames   decode the versions, compute targets (PSNR, SSIM vs lossless; pixel cues)  -> frames.csv.gz
  extract  embed every frame (lossless + versions) with each frame encoder             -> EMB/t2_quality/<model>.pt
  probe    per model, layer, codec: ridge regression from embedding to each target, "within" variant: embeddings
           and targets demeaned over the 8 versions of a frame. Trained on one film, predicted on the other
           (both directions), 3 seeds with 80% clip subsampling, alpha by 5-fold CV over clips  -> preds/<model>.npz
  score    pairwise ranking accuracy: over all pairs of versions of a frame, is the predicted order the true order?
           Averaged per codec and over codecs ("mean"); 95% CI from 1000 clip bootstraps  -> summary.csv

usage: python experiments/t2_quality.py [--stages frames,extract,probe,score] [--models a,b] [--limit N clips]
"""
import argparse, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import *
from common.frame_encoders import MODELS, LABEL, FrameEncoder, depth_layers

V = 8                           # versions per study frame
STUDY = list(range(V - 1, NF))  # study frames j = 7..15 (each has 8 earlier start points k)
TARGETS = ["psnr", "ssim", "grid4_x", "lap_var", "band7"]
ALPHAS = 10.0 ** np.arange(-5, 2.01, 0.5)

p = argparse.ArgumentParser()
p.add_argument("--stages", default="frames,extract,probe,score")
p.add_argument("--models", default=",".join(MODELS))
p.add_argument("--limit", type=int, default=0)
p.add_argument("--workers", type=int, default=16)
p.add_argument("--out", default=str(RESULTS / "t2_quality"))
p.add_argument("--emb_root", default=str(EMB / "t2_quality"))
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--folds", type=int, default=5)
p.add_argument("--subsample", type=float, default=0.8)
p.add_argument("--n_boot", type=int, default=1000)
p.add_argument("--bs", type=int, default=64)
args = p.parse_args()
OUT = args.out
os.makedirs(OUT, exist_ok=True)
NAMES = args.models.split(",")
dev = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- stage frames
def needed(k):
    """study frames j that have a version in the encode starting at k"""
    return [j for j in STUDY if j - V + 1 <= k <= j]


def decode(path, pos, rgb=False):
    """frames at positions `pos` (luma or RGB) and the picture type of every frame"""
    out, types = {}, []
    with av.open(path) as cont:
        st = cont.streams.video[0]
        st.thread_type = "AUTO"
        for m, fr in enumerate(cont.decode(st)):
            types.append(ptype(fr))
            if m in pos:
                out[m] = fr.to_ndarray(format="rgb24") if rgb else y_plane(fr)
    return out, types


def clip_rows(r):
    """rows of one clip: the lossless study frames (codec "lossless", embedded but not probed) and every version"""
    cv2.setNumThreads(1)
    s, n = xiph_seq(r["clip"]), r["n"]
    h, w = cv2.imread(f"{s}/00001.png").shape[:2]
    ref = ref_y(s, n, w, h)
    assert len(ref) == n, (r["clip"], len(ref), n)
    g = sample_idx(n)
    base = {"clip": r["clip"], "film": r["film"], "n": n}
    rows = [{**base, "codec": "lossless", "k": -1, "j": j, "src": int(g[j]), "pos": -1, "steps": -1, **dict(zip(PIX, pixel_metrics(ref[g[j]])))} for j in STUDY]
    for codec in CODECS:
        for k in range(NF):
            js = needed(k)
            if not js:
                continue
            path = xiph_chop_path(codec, r["clip"], k)
            pos = {int(g[j] - g[k]): j for j in js}     # position of study frame j inside the encode starting at k
            ys, types = decode(path, pos)
            assert len(types) == n - g[k], (path, len(types), n - g[k])
            for q, j in pos.items():
                y = ys[q]
                rows.append({**base, "codec": codec, "k": k, "j": j, "src": int(g[j]), "pos": q, "steps": j - k, "ftype": types[q], "is_I": float(types[q] == "I"),
                             "psnr": psnr(y, ref[g[j]]), "ssim": ssim(y, ref[g[j]]), **dict(zip(PIX, pixel_metrics(y)))})
    return rows


def stage_frames():
    c = xiph_clips()[:args.limit or None]
    t0 = time.time()
    rows = []
    with Pool(args.workers) as pool:
        for a in pool.imap_unordered(clip_rows, c.to_dict("records")):
            rows += a
    df = pd.DataFrame(rows)
    df["codec"] = pd.Categorical(df.codec, ["lossless"] + CODECS)
    df = df.sort_values(["film", "clip", "codec", "j", "k"]).reset_index(drop=True)
    df["codec"] = df.codec.astype(str)
    df["row"] = np.arange(len(df))      # row index = index into the embedding arrays
    df.to_csv(f"{OUT}/frames.csv.gz", index=False)
    e = df[df.codec != "lossless"]
    print("frames", round(time.time() - t0, 1), "s, clips", len(c), "rows", len(df), flush=True)
    print(e.groupby(["codec", "steps"]).psnr.mean().unstack().round(2).to_string(), flush=True)
    assert (e.groupby(["codec", "clip", "j"]).size() == V).all()
    assert (e[e.steps == 0].is_I == 1).all()     # the first frame of every encode is an I-frame


# ---------------------------------------------------------------- stage extract
class ClipFrames(torch.utils.data.Dataset):
    """item i = (row indices, RGB frames) of all rows of clip i (decodes each encode once)"""

    def __init__(self, df):
        self.g = [d for _, d in df.groupby("clip", sort=False)]

    def __len__(self):
        return len(self.g)

    def __getitem__(self, i):
        d = self.g[i]
        imgs = {}
        for r in d[d.codec == "lossless"].itertuples():
            imgs[r.row] = cv2.cvtColor(cv2.imread(f"{xiph_seq(r.clip)}/{r.src + 1:05d}.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for (codec, k), e in d[d.codec != "lossless"].groupby(["codec", "k"]):
            fr, _ = decode(xiph_chop_path(codec, e["clip"].iloc[0], int(k)), set(e.pos.astype(int)), rgb=True)
            for r in e.itertuples():
                imgs[r.row] = fr[int(r.pos)]
        rows = np.array(sorted(imgs))
        return rows, np.stack([imgs[x] for x in rows])


def stage_extract():
    df = pd.read_csv(f"{OUT}/frames.csv.gz")
    os.makedirs(args.emb_root, exist_ok=True)
    names = [n for n in NAMES if not os.path.exists(f"{args.emb_root}/{n}.pt")]
    if not names:
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    encs = {n: FrameEncoder(n) for n in names}
    print("loaded", {n: (e.depth, e.layers) for n, e in encs.items()}, round(time.time() - t0, 1), "s", flush=True)
    store = {n: {l: None for l in e.layers} for n, e in encs.items()}
    dl = torch.utils.data.DataLoader(ClipFrames(df), batch_size=None, num_workers=min(4, args.workers), prefetch_factor=2)
    t1, nf = time.time(), 0
    for rows, x in dl:
        x = x.cuda(non_blocking=True)
        for n, e in encs.items():
            outs = {l: [] for l in e.layers}
            for s in range(0, len(x), args.bs):
                for l, v in e(x[s:s + args.bs]).items():
                    outs[l].append(v.half().cpu())
            for l, v in outs.items():
                v = torch.cat(v).numpy()
                if not np.isfinite(v).all():
                    print("NONFINITE", n, l, flush=True)
                if store[n][l] is None:
                    store[n][l] = np.zeros((len(df), v.shape[1]), np.float16)
                store[n][l][rows.numpy()] = v
        nf += len(rows)
    el = time.time() - t1
    print(f"extracted {nf} frames in {el:.0f} s ({nf / el:.1f} frames/s)", flush=True)
    assert nf == len(df)
    for n in encs:
        torch.save({"n_rows": len(df), "layers": {tag: torch.from_numpy(store[n][l]) for tag, l in depth_layers(n).items()}, "L": depth_layers(n)},
                   f"{args.emb_root}/{n}.pt.tmp")
        os.replace(f"{args.emb_root}/{n}.pt.tmp", f"{args.emb_root}/{n}.pt")


# ---------------------------------------------------------------- stage probe
def gram(x, y):
    return x.T @ x, x.T @ y


def solve(G, b, alphas):
    """ridge solutions (G + a I)^-1 b for every alpha, via one eigendecomposition of G"""
    ev, Vv = torch.linalg.eigh(G)
    Vb = Vv.T @ b
    return [Vv @ (Vb / (ev[:, None] + a)) for a in alphas]


def ridge(Ztr, ytr, gtr, Zte, seed):
    """ridge from Z to every target column (standardised), on a random 80% of the training clips (groups gtr).
    alpha per target by k-fold CV over clips; returns test predictions in target units and the chosen alphas."""
    rng = np.random.default_rng(seed)
    ug = np.unique(gtr)
    keep = set(rng.choice(ug, size=max(1, int(round(args.subsample * len(ug)))), replace=False))
    m = np.array([g in keep for g in gtr])
    Zs, ys, gs = Ztr[m], ytr[m], gtr[m]
    ym, ysd = ys.mean(0), ys.std(0) + 1e-12
    yz = torch.from_numpy((ys - ym) / ysd).to(dev, torch.float64)
    x = torch.from_numpy(Zs).to(dev, torch.float64)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    x = (x - mu) / sd
    ufold = rng.permutation(np.unique(gs))
    fold = {g: i % args.folds for i, g in enumerate(ufold)}
    f = np.array([fold[g] for g in gs])
    n = len(x)
    G, b = gram(x, yz)
    sse = torch.zeros(len(ALPHAS), yz.shape[1], dtype=torch.float64, device=dev)
    for k in range(min(args.folds, len(ufold))):
        rk = torch.from_numpy(np.where(f == k)[0]).to(dev)
        Gk, bk = gram(x[rk], yz[rk])
        Ws = solve(G - Gk, b - bk, ALPHAS * n)        # fit without fold k (Gram matrices are additive)
        P = torch.stack([x[rk] @ W for W in Ws], 0)
        sse += ((P - yz[rk][None]) ** 2).sum(1)
    best = sse.argmin(0).cpu().numpy()
    Ws = solve(G, b, ALPHAS * n)
    W = torch.stack([Ws[best[t]][:, t] for t in range(yz.shape[1])], 1)
    xt = (torch.from_numpy(Zte).to(dev, torch.float64) - mu) / sd
    return (xt @ W).cpu().numpy() * ysd + ym, ALPHAS[best]


def demean(a, key):
    """subtract the mean over rows with the same key (here: the 8 versions of a frame)"""
    a = pd.DataFrame(a)
    return (a - a.groupby(key).transform("mean")).values


def stage_probe():
    df = pd.read_csv(f"{OUT}/frames.csv.gz")
    e = df[df.codec != "lossless"].reset_index(drop=True)
    e["frame"] = e["clip"] + "/" + e.j.astype(str)
    n_clips = e["clip"].nunique() // 2
    os.makedirs(f"{OUT}/preds", exist_ok=True)
    for name in NAMES:
        out = f"{OUT}/preds/{name}.npz"
        if os.path.exists(out):
            continue
        t0 = time.time()
        E = torch.load(f"{args.emb_root}/{name}.pt", weights_only=False)
        assert E["n_rows"] == len(df)
        res = {}
        for tag in ("third", "last"):
            X = E["layers"][tag].float().numpy()
            P = np.full((len(e), len(TARGETS)), np.nan)
            for codec in CODECS:
                s = e[e.codec == codec]
                Z, Y = X[s.row.values], s[TARGETS].values.astype(np.float64)
                Z, Y = demean(Z, s.frame.values), demean(Y, s.frame.values)
                cv_unit = (s["clip"] if n_clips >= args.folds else s.frame).values
                for tr, te in (("bbb", "ed"), ("ed", "bbb")):
                    ktr, kte = (s.film == tr).values, (s.film == te).values
                    Ps = [ridge(Z[ktr], Y[ktr], cv_unit[ktr], Z[kte], seed)[0] for seed in range(args.seeds)]
                    P[s.index.values[kte]] = np.mean(Ps, 0)
            res[f"{tag}_within"] = P.astype(np.float32)
        np.savez_compressed(out, row=e.row.values, **res)
        print(name, "probed", round(time.time() - t0, 1), "s", flush=True)


# ---------------------------------------------------------------- stage score
def pair_stats(Y, P):
    """Y, P (frames, V): per pair of versions, hit = predicted order matches true order (0.5 if the prediction ties);
    pairs with a true tie are excluded (ok = False)"""
    iu = np.triu_indices(Y.shape[1], 1)
    dy = (Y[:, :, None] - Y[:, None, :])[:, iu[0], iu[1]]
    dp = (P[:, :, None] - P[:, None, :])[:, iu[0], iu[1]]
    ok = dy != 0
    hit = np.where(dp == 0, 0.5, (np.sign(dp) == np.sign(dy)).astype(float)) * ok
    return hit, ok


def boot_counts(n, n_boot, seed=0):
    """clip bootstrap as count vectors: row b = how often each clip is drawn in resample b"""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(np.float64)


def summarize(cl_hit, cl_ok, C):
    """accuracy (hits / valid pairs) per codec and its mean over codecs, with bootstrap CIs"""
    acc = {c: cl_hit[c].sum() / cl_ok[c].sum() for c in CODECS}
    bs = {c: (C @ cl_hit[c]) / (C @ cl_ok[c]) for c in CODECS}
    out = []
    for c in CODECS + ["mean"]:
        a = np.mean(list(acc.values())) if c == "mean" else acc[c]
        b = np.mean(np.stack(list(bs.values())), 0) if c == "mean" else bs[c]
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
        out.append({"codec": c, "acc": a, "ci_lo": lo, "ci_hi": hi, "boot_std": np.nanstd(b, ddof=1),
                    "n_pairs": int(sum(cl_ok[x].sum() for x in CODECS)) if c == "mean" else int(cl_ok[c].sum())})
    return out


def stage_score():
    df = pd.read_csv(f"{OUT}/frames.csv.gz")
    e = df[df.codec != "lossless"].reset_index(drop=True)
    e = e.sort_values(["codec", "film", "clip", "j", "k"])     # consecutive blocks of V rows = the versions of one frame
    uc = sorted(e["clip"].unique())
    ci = {c: i for i, c in enumerate(uc)}
    C = boot_counts(len(uc), args.n_boot)
    grp = {c: e[e.codec == c] for c in CODECS}
    gclip = {c: np.array([ci[x] for x in grp[c]["clip"].values[::V]]) for c in CODECS}
    Ytrue = {c: grp[c][TARGETS].values.reshape(-1, V, len(TARGETS)) for c in CODECS}
    summ = []
    for name in NAMES:
        f = f"{OUT}/preds/{name}.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f)
        pos = pd.Series(np.arange(len(z["row"])), index=z["row"])
        for key in [k for k in z.files if k != "row"]:
            tag, variant = key.split("_")
            Pall = z[key]
            for t_i, t in enumerate(TARGETS):
                cl_hit, cl_ok = {}, {}
                for c in CODECS:
                    y = Ytrue[c][:, :, t_i]
                    P = Pall[pos[grp[c].row.values].values, t_i].reshape(-1, V)
                    hit, ok = pair_stats(y, P)
                    cl_hit[c] = np.bincount(gclip[c], hit.sum(1), len(uc))    # per-clip sums, for the clip bootstrap
                    cl_ok[c] = np.bincount(gclip[c], ok.sum(1), len(uc))
                for r in summarize(cl_hit, cl_ok, C):
                    summ.append({"model": name, "label": LABEL[name], "layer": tag, "L": depth_layers(name)[tag], "variant": variant, "target": t, **r})
    S = pd.DataFrame(summ)
    S.to_csv(f"{OUT}/summary.csv", index=False)
    pd.set_option("display.width", 250)
    if len(S):
        print(S[S.codec == "mean"].pivot_table(index=["label", "layer"], columns="target", values="acc", sort=False).round(3).to_string())


if __name__ == "__main__":
    for st in args.stages.split(","):
        t0 = time.time()
        globals()[f"stage_{st}"]()
        print("stage", st, "done", round(time.time() - t0, 1), "s", flush=True)
