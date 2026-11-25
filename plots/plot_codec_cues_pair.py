"""Figure codec_cues_pair: share of Xiph videos (4 codecs x fwd/bwd encodes pooled) whose cue is higher in the
first half than in the second half of the 16 sampled frames (brown), and the reverse (green), with 95% clip-bootstrap
CIs. Input: RESULTS/codec_cues/xiph_frames16.csv.gz"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "codec_cues/xiph_frames16.csv.gz"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else FIGURES
NAME = "codec_cues_pair"
LABELS = ("first half higher", "second half higher")
BROWN, GREEN = "#AB7044", "#85C345"
COLS = ["PSNR", "SSIM", "Bytes", "I-frames", "Periodicity", "Lap. Var.", "High Band"]
METRICS = ["psnr", "ssim", "bytes", "is_I", "grid4_x", "lap_var", "band7"]
CODECS = ["h264", "h264crf35", "h265", "vp9"]
EXPECT = [0.75, 0.7475, 0.93125, 0.9915, 0.72625, 0.595, 0.635]   # published values, checked on the full data
N_BOOT = 1000


def half_diff(v):
    """sum over the second half minus sum over the first half"""
    v = np.asarray(v, float)
    k = len(v) // 2
    return float(np.nansum(v[len(v) - k:]) - np.nansum(v[:k]))


def hit(d):
    """1 if the first half is higher, 0.5 on a tie, 0 otherwise (NaN stays NaN)"""
    d = -np.asarray(d, float)
    return np.where(np.isnan(d), np.nan, np.where(d > 0, 1.0, np.where(d == 0, 0.5, 0.0)))


def boot(h, seed=0):
    """95% CI of the mean, resampling clips (rows of h: one clip, its 8 codec/direction versions together)"""
    rng = np.random.default_rng(seed)
    m = np.array([np.nanmean(h[rng.integers(0, len(h), len(h))]) for _ in range(N_BOOT)])
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(lo), float(hi)


import pandas as pd
df = pd.read_csv(SRC)
clips = np.array(sorted(df[df.codec.isin(CODECS)]["clip"].unique()))
X, LO, HI = [], [], []
for st in METRICS:
    cols = []
    for ver in CODECS:
        a = df[df.codec == ver]
        sc = a.groupby(["clip", "direction"])[st].apply(lambda v: half_diff(v.values)).unstack("direction").reindex(clips)
        cols += [hit(sc[d].values) for d in ("fwd", "bwd")]
    h = np.stack(cols, 1)      # (clips, 8)
    lo, hi = boot(h)
    X.append(float(np.nanmean(h)))
    LO.append(lo)
    HI.append(hi)
X, LO, HI = map(np.array, (X, LO, HI))
if len(clips) == 100:
    assert np.allclose(X, EXPECT, atol=0.005), X

B_IN, T_IN, AX_IN = 0.42, 0.21, 1.05 * 1.04     # bottom margin, top margin, axes height (inches)
FH = B_IN + AX_IN + T_IN
fig, ax = plt.subplots(figsize=(3.25, FH))
chance_band(ax)
ticks, cur = [], 0.0
for i in range(len(X)):
    bar(ax, cur, (X[i], LO[i], HI[i]), BROWN)
    bar(ax, cur + W + G_IN, (1 - X[i], 1 - HI[i], 1 - LO[i]), GREEN)
    ticks.append(cur + (W + G_IN) / 2)
    cur += 2 * W + G_IN + G_GRP
    if i == 3:
        cur += G_SEC - G_GRP       # gap between metadata cues and pixel cues
ax.set_xlim(-0.8, cur - G_GRP + 0.1)
ax.set_ylim(0, 1.04)
ax.set_yticks([0, .5, 1])
ax.set_xticks(ticks)
ax.set_xticklabels(COLS, rotation=30, ha="right", va="top", rotation_mode="anchor", fontsize=7.5, color=INK)
ax.tick_params(length=0, pad=1.5)
ax.tick_params(axis="y", labelsize=7, colors=MUTED)
ax.yaxis.grid(True, color="#E4E6EA", lw=0.5, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.set_ylabel("share of videos", fontsize=7.5, color=INK)
fig.subplots_adjust(left=0.115, right=0.995, bottom=B_IN / FH, top=1 - T_IN / FH)
fig.legend(handles=[Patch(color=BROWN, label=LABELS[0]), Patch(color=GREEN, label=LABELS[1])],
           loc="upper center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0), handlelength=1, handleheight=1, handletextpad=0.4, columnspacing=1.0)
os.makedirs(OUT, exist_ok=True)
fig.savefig(OUT / f"{NAME}.pdf")
fig.savefig(OUT / f"{NAME}.png", dpi=250)
pd.DataFrame({"metric": COLS, "x": X, "ci_lo": LO, "ci_hi": HI, "one_minus_x": 1 - X, "one_minus_ci_lo": 1 - HI, "one_minus_ci_hi": 1 - LO, "n_clips": len(clips)}).to_csv(OUT / f"{NAME}.csv", index=False)
plt.close(fig)
