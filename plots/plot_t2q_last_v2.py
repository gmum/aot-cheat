"""Figure t2q_last_v2: pairwise ranking accuracy of the frame-quality probes (last layer, "within" variant, mean over
codecs) per model and target, with 95% CIs. Models are ordered by their mean accuracy over targets and over both
probed layers (third + last). Input: RESULTS/t2_quality/summary.csv"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "t2_quality/summary.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else FIGURES
NAME = "t2q_last_v2"
LAYER = "last"
METRICS = [("band7", "High Band", "#1F78B4", "o"), ("grid4_x", "Periodicity", "#E9B824", "o"), ("lap_var", "Laplacian Var.", "#009E73", "o"),
           ("psnr", "PSNR", "#D55E00", "o"), ("ssim", "SSIM", "#8E6BBF", "o")]
LO, HI = 0.5, 0.72           # x range; values outside are drawn at the edge with a marker
TICKS = [0.5, 0.6, 0.7]
YFONT = 8.5

import pandas as pd
from matplotlib.lines import Line2D
df = pd.read_csv(SRC).query("codec == 'mean' and variant == 'within'")
df["label"] = df.label.str.replace(r"-L$", "", regex=True)       # "ConvNeXt-L" -> "ConvNeXt"
D = {(r.label, r.layer, r.target): r for r in df.itertuples()}
models = list(dict.fromkeys(df.label))
MEAN = {m: np.mean([D[(m, l, t)].acc for t, *_ in METRICS for l in ("third", "last") if (m, l, t) in D]) for m in models}
order = sorted(models, key=lambda m: -MEAN[m])
N = len(order)
jit = np.linspace(-.33, .33, len(METRICS))     # vertical offsets of the 5 targets within a model row

h = [Line2D([], [], marker=mk, ls="-", lw=1, ms=4.6, color=c, label=l) for _, l, c, mk in METRICS]
h += [Line2D([], [], color=INK, lw=0.8, alpha=.4, label="95% CI")]
shown = [D[(m, LAYER, t)].acc for m in order for t, *_ in METRICS if (m, LAYER, t) in D]
h += [Line2D([], [], marker="x", ls="", ms=5.5, mec=INK, label="< 0.5 (shown at 0.5)")] if min(shown) < LO else []
h += [Line2D([], [], marker=">", ls="", ms=4.6, mfc=INK, mec=INK, label=f"> {HI:g} (shown at {HI:g})")] if max(shown) > HI else []
BOT = 0.2 * -(-len(h) // 3) + 0.3            # legend height: 0.2 in per row of 3 entries
H = 0.312 * N + 0.25 + BOT

fig, ax = plt.subplots(figsize=(3.49, H))
for i in range(0, N, 2):
    ax.axhspan(i - .5, i + .5, color="#F3F4F6", zorder=0, lw=0)
for yi, m in enumerate(order):
    ax.plot([LO, HI], [yi, yi], color="#D5D8DD", lw=0.5, zorder=2)
    for j, (t, _, col, mk) in enumerate(METRICS):
        if (m, LAYER, t) not in D:
            continue
        r = D[(m, LAYER, t)]
        yy = yi + jit[j]
        ax.plot([max(r.ci_lo, LO), min(r.ci_hi, HI)], [yy, yy], color=col, lw=0.9, alpha=.4, zorder=3, solid_capstyle="butt")
        if r.acc < LO:
            ax.scatter(LO, yy, s=20, marker="x", lw=1.2, color=col, zorder=4, clip_on=False)
        elif r.acc > HI:
            ax.scatter(HI, yy, s=19, marker=">", lw=0, color=col, zorder=4, clip_on=False)
        else:
            ax.scatter(r.acc, yy, s=19, marker=mk, lw=0, zorder=4, color=col, clip_on=False)
ax.set_xlim(LO, HI)
ax.set_ylim(N - .5, -.5)
ax.set_xticks(TICKS)
ax.set_xticklabels([f"{x:g}" for x in TICKS])
ax.set_yticks(range(N))
ax.set_yticklabels(order, fontsize=YFONT, color=INK)
ax.tick_params(length=0, pad=2)
ax.tick_params(axis="y", pad=5)
ax.tick_params(axis="x", labelsize=8, colors=MUTED)
for sp in ax.spines.values():
    sp.set_visible(False)
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0), handlelength=1.3, columnspacing=0.7)
fig.subplots_adjust(left=0.31, right=0.985, bottom=BOT / H, top=1 - 0.25 / H)
os.makedirs(OUT, exist_ok=True)
fig.savefig(OUT / f"{NAME}.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT / f"{NAME}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
plt.close(fig)
df[(df.label.isin(order)) & (df.layer == LAYER) & (df.target.isin([t for t, *_ in METRICS]))].to_csv(OUT / f"{NAME}.csv", index=False)
