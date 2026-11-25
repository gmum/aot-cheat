"""Attentive arrow-of-time probe on all V-JEPA 2 L24 tokens (right panel of figure vjepa2_layers_aot_attn).

Probe: one learned query cross-attends (16 heads) to the 8 x 256 tokens of a clip, followed by an MLP block and a
2-way head. Trained for one pass over ssv2_train (batches of 8 clips, probe steps of 4, AdamW lr 1e-4, wd 0.01,
bf16 autocast); for each seed a fixed random half of the training clips is shown time-flipped (label 0), the
rest as decoded (label 1). 3 seeds. Tokens are computed on the fly (too large to store).
Evaluation as in linear_probes.py: both presentations of every clip, correct if the probe calls the
content-forward presentation forward; accuracy averaged over seeds, 95% CI by clip bootstrap.

stages: train (-> probes/*.pt, resumable via train_ckpt.pt), eval (-> logits/<set>.npz), then always the summary
        -> RESULTS/attn_probes/results_summary.csv

usage: python experiments/attn_probes.py [--stages train,eval] [--sets ...] [--limit N]
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import *
from common.video_models import VJepa2, DEV

LAYER = 24
SETS = ["aot_native", "aot_h264_fwd", "aot_h264_bwd", "aotcf_lossless", "aotcf_h264_fwd", "aotcf_h264_bwd"]

p = argparse.ArgumentParser()
p.add_argument("--stages", default="train,eval")
p.add_argument("--sets", default=",".join(SETS))
p.add_argument("--out", default=str(RESULTS / "attn_probes"))
p.add_argument("--limit", type=int, default=0)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--pbs", type=int, default=4)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--wd", type=float, default=0.01)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--ckpt_every", type=int, default=500)
args = p.parse_args()
OUT = Path(args.out)


class AttnProbe(nn.Module):
    """cross-attention pooler (1 query, no positional embedding) + MLP block + LayerNorm/MLP head -> 2 logits"""

    def __init__(self, d, heads=16, mlp_ratio=4):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.q, std=0.02)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Linear(mlp_ratio * d, d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, x):
        k = self.norm1(x)
        q = self.q.expand(len(x), -1, -1)
        q = q + self.attn(q, k, k, need_weights=False)[0]
        q = q + self.mlp(self.norm2(q))
        return self.head(q[:, 0])


def kstr(s):
    return f"vjepa2_L{LAYER}_s{s}"


def make_probes(net):
    """one probe + optimizer per seed; the init seed (1000 * seed + layer) fixes each probe independently"""
    P, O = {}, {}
    for s in range(args.seeds):
        torch.manual_seed(1000 * s + LAYER)
        P[s] = AttnProbe(net.dim).to(DEV)
        O[s] = torch.optim.AdamW(P[s].parameters(), lr=args.lr, weight_decay=args.wd)
    return P, O


def train(net):
    rows = set_rows(TRAIN_SET)
    rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))][:args.limit or None]   # fixed shuffled order
    N = len(rows)
    rev = {s: np.random.default_rng(100 + s).random(N) < 0.5 for s in range(args.seeds)}            # clips shown flipped, per seed
    for i, r in enumerate(rows):
        r["i"] = i
    P, O = make_probes(net)
    ck = OUT / "train_ckpt.pt"
    start, stats = 0, {kstr(s): [0, 0.0, 0, 0] for s in P}     # [samples, loss sum, correct, steps] since the last log
    if ck.exists():
        c = torch.load(ck, weights_only=False)
        for s in P:
            P[s].load_state_dict(c["probes"][kstr(s)])
            O[s].load_state_dict(c["opts"][kstr(s)])
        start, stats = c["batch"], c["stats"]
        print("resumed at batch", start, flush=True)
    nb, t0, skipped = (N + args.bs - 1) // args.bs, time.time(), 0
    log = open(OUT / "train_log.csv", "a")
    for bi, b in enumerate(loader(rows[start * args.bs:], args.bs, args.workers), start=start):
        ok = [x for x in b if x["ok"]]
        skipped += len(b) - len(ok)
        if ok:
            xs = [torch.from_numpy(x["rgb"]).to(DEV, non_blocking=True) for x in ok]
            idx = np.array([x["row"]["i"] for x in ok])
            a, f = net.tokens(xs)[LAYER]
            for s in range(args.seeds):
                rv = torch.from_numpy(rev[s][idx]).to(DEV)
                x = torch.where(rv[:, None, None], f, a)
                y = (~rv).long()
                P[s].train()
                for j in range(0, len(x), args.pbs):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lo = P[s](x[j:j + args.pbs])
                    loss = F.cross_entropy(lo.float(), y[j:j + args.pbs])
                    O[s].zero_grad(set_to_none=True)
                    loss.backward()
                    O[s].step()
                    st = stats[kstr(s)]
                    st[0] += len(lo)
                    st[1] += loss.item() * len(lo)
                    st[2] += (lo.argmax(1) == y[j:j + args.pbs]).sum().item()
                    st[3] += 1
        done = bi + 1
        if done % 50 == 0 or done == nb:
            print(f"batch {done}/{nb} skipped {skipped} {time.time() - t0:.0f}s run_acc {stats[kstr(0)][2] / max(stats[kstr(0)][0], 1):.3f}", flush=True)
            for k, v in stats.items():
                log.write(f"{done},{k},{v[0]},{v[1] / max(v[0], 1):.5f},{v[2] / max(v[0], 1):.5f}\n")
            log.flush()
            stats = {k: [0, 0.0, 0, v[3]] for k, v in stats.items()}
        if done % args.ckpt_every == 0 and done < nb:
            torch.save({"batch": done, "stats": stats, "probes": {kstr(s): v.state_dict() for s, v in P.items()},
                        "opts": {kstr(s): v.state_dict() for s, v in O.items()}}, str(ck) + ".tmp")
            os.replace(str(ck) + ".tmp", ck)
    for s, v in P.items():
        torch.save(v.state_dict(), OUT / f"probes/{kstr(s)}.pt")
    json.dump({"n_train": N, "skipped_last_run": skipped, "steps": {k: v[3] for k, v in stats.items()}}, open(OUT / "train_info.json", "w"), indent=1)
    if ck.exists():
        os.remove(ck)
    print("TRAIN DONE", f"{time.time() - t0:.0f}s", flush=True)
    return P


@torch.no_grad()
def evaluate(net, P, sets):
    """logit(forward) - logit(backward) of both presentations for every clip and seed"""
    for k in P.values():
        k.eval()
    for s in sets:
        f_out = OUT / f"logits/{s}.npz"
        if f_out.exists():
            continue
        rows = set_rows(s)[:args.limit or None]
        bs, wk = (2, 2) if s in BIG_SETS else (args.bs, args.workers)
        lg, vid, skipped, t0 = {kstr(sd): [] for sd in P}, [], 0, time.time()
        for b in loader(rows, bs, wk):
            ok = [x for x in b if x["ok"]]
            skipped += len(b) - len(ok)
            if not ok:
                continue
            xs = [torch.from_numpy(x["rgb"]).to(DEV, non_blocking=True) for x in ok]
            del b
            vid += [x["row"]["vid"] for x in ok]
            a, f = net.tokens(xs)[LAYER]
            for sd in P:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    la, lf = P[sd](a).float(), P[sd](f).float()
                lg[kstr(sd)].append(torch.stack([la[:, 1] - la[:, 0], lf[:, 1] - lf[:, 0]], 1).cpu().numpy())
        np.savez_compressed(str(f_out) + ".tmp.npz", vid=np.array(vid), skipped=skipped, **{k: np.concatenate(v) for k, v in lg.items()})
        os.replace(str(f_out) + ".tmp.npz", f_out)
        print("EVAL", s, "clips", len(vid), "skipped", skipped, f"{time.time() - t0:.0f}s", flush=True)


def summarize(sets):
    summ = []
    for s in sets:
        z = np.load(OUT / f"logits/{s}.npz")
        fwd_map = {r["vid"]: r["fwd"] for r in set_rows(s)}
        FWD = np.array([fwd_map[v] for v in z["vid"]])
        hs = []
        for sd in range(args.seeds):
            lg = z[kstr(sd)]
            hs.append(np.c_[(lg[:, 0] > 0) == FWD, (lg[:, 1] > 0) == ~FWD].astype(float))
        h = np.mean(hs, 0)
        lo, hi = boot_ci(h)
        summ.append({"model": "vjepa2", "layer": LAYER, "probe": "attn", "set": s, "n": len(h), "acc": h.mean(), "ci_lo": lo, "ci_hi": hi,
                     "acc_asis": h[:, 0].mean(), "acc_flip": h[:, 1].mean(), "acc_seed_sd": float(np.std([x.mean() for x in hs], ddof=1)) if len(hs) > 1 else 0.0})
    df = pd.DataFrame(summ)
    df.to_csv(OUT / "results_summary.csv", index=False)
    print(df.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    for d in ("", "probes", "logits"):
        os.makedirs(OUT / d, exist_ok=True)
    sets, stages = args.sets.split(","), args.stages.split(",")
    print(vars(args), flush=True)
    net = VJepa2([LAYER]) if ("train" in stages or "eval" in stages) else None
    if "train" in stages:
        P = train(net)
    if "eval" in stages:
        if "train" not in stages:
            P, _ = make_probes(net)
            for s in P:
                P[s].load_state_dict(torch.load(OUT / f"probes/{kstr(s)}.pt"))
        evaluate(net, P, sets)
    summarize(sets)
