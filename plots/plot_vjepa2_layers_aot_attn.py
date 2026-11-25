"""Figure vjepa2_layers_aot_attn: V-JEPA 2 linear-probe accuracy over layers 4..24 on COCOCHAOS and AoT-CF
(lossless / H.264 forward / H.264 backward), and the attentive probe (L24) on AoT-PPB and AoT-CF.
Inputs: RESULTS/linear_probes/results_summary.csv, RESULTS/attn_probes/results_summary.csv"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *
from matplotlib.lines import Line2D

LAYERS_SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "linear_probes/results_summary.csv"
ATTN_SRC = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS / "attn_probes/results_summary.csv"
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else FIGURES
NAME = "vjepa2_layers_aot_attn"
LINES = [("COCOCHAOS", [("lossless", "coco_lossless", "o"), ("fwd", "coco_h264_fwd", "s"), ("bwd", "coco_h264_bwd", "^")]),
         ("AoT-CF", [("lossless", "aotcf_lossless", "o"), ("fwd", "aotcf_h264_fwd", "s"), ("bwd", "aotcf_h264_bwd", "^")])]
ATTN_SECTIONS = [("AoT-PPB", ("orig", "aot_native"), ("aot_h264_fwd", "aot_h264_bwd")),
                 ("AoT-CF", ("lossless", "aotcf_lossless"), ("aotcf_h264_fwd", "aotcf_h264_bwd"))]


def style(ax, ylabel):
    chance_band(ax)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.tick_params(length=0, pad=2, labelsize=7, colors=MUTED, labelleft=ylabel)
    ax.yaxis.grid(True, color="#E4E6EA", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    if ylabel:
        ax.set_ylabel("accuracy", fontsize=7.5, color=INK)


import pandas as pd
ldf = pd.read_csv(LAYERS_SRC).query("model == 'vjepa2' and probe == 'concat' and layer % 4 == 0")
adf = pd.read_csv(ATTN_SRC).query("probe == 'attn' and model == 'vjepa2' and layer == 24")
T = {r.set: (r.acc, r.ci_lo, r.ci_hi) for r in adf.itertuples()}

fig, axes = plt.subplots(1, 3, sharey=True, figsize=(6.87, 1.95), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
# left two panels: accuracy vs layer with CI bands
for i, (ax, (title, lines)) in enumerate(zip(axes, LINES)):
    style(ax, i == 0)
    for key, s, mk in lines:
        d = ldf[ldf.set == s].sort_values("layer")
        ax.fill_between(d.layer, d.ci_lo, d.ci_hi, color=COL[key], alpha=0.18, lw=0, zorder=2)
        ax.plot(d.layer, d.acc, color=COL[key], lw=2, marker=mk, ms=4.5, mec="white", mew=0.6, zorder=3)
    layers = sorted(ldf.layer.unique())
    ax.set_xticks(layers)
    ax.set_xlim(layers[0] - 1.2, layers[-1] + 1.2)
    ax.set_xlabel("layer", fontsize=7.5, color=INK)
    ax.set_title(f"{title}  (linear probe)", loc="left", fontsize=9, fontweight="bold", color=INK, pad=3)

# right panel: attentive probe bars
ax = axes[2]
style(ax, False)
spans, cur = [], 0.0
for sec, (dkey, ds), (f, b) in ATTN_SECTIONS:
    x0 = cur
    bar(ax, cur, T[ds], COL[dkey])
    cur += W + G_GRP
    bar(ax, cur, T[f], COL["fwd"])
    bar(ax, cur + W + G_IN, T[b], COL["bwd"])
    cur += 2 * W + G_IN + G_GRP
    spans.append((x0 - W / 2, cur - G_GRP - W / 2, sec))
    cur += G_SEC - G_GRP
ax.set_xlim(-0.8, cur - G_SEC + 0.3)
ax.set_xticks([(a + b) / 2 for a, b, _ in spans])
ax.set_xticklabels([s for _, _, s in spans], fontsize=7.5, color=INK)
ax.tick_params(axis="x", pad=10)
tr = ax.get_xaxis_transform() + ScaledTranslation(0, -5 / 72, fig.dpi_scale_trans)
for a, b, _ in spans:
    ax.plot([a + 0.1, b - 0.1], [0, 0], transform=tr, color=MUTED, lw=0.6, clip_on=False)
ax.set_title("AoT  (attentive probe)", loc="left", fontsize=9, fontweight="bold", color=INK, pad=3)

# move the right panel a little and separate it with a dashed vertical line
fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.8, wspace=0.1)
p1, p2 = axes[1].get_position(), axes[2].get_position()
axes[2].set_position([p2.x0 + 0.03, p2.y0, p2.width - 0.03, p2.height])
xs = (p1.x1 + p2.x0 + 0.03) / 2
fig.add_artist(Line2D([xs, xs], [0.06, 0.9], transform=fig.transFigure, color="#C8CCD2", lw=0.8, ls=(0, (10, 5))))
fig.legend(handles=legend_handles(r"H.264$_\mathregular{23}$ forward", r"H.264$_\mathregular{23}$ backward"),
           loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02), handlelength=1, handleheight=1, columnspacing=1.6)
os.makedirs(OUT, exist_ok=True)
fig.savefig(OUT / f"{NAME}.pdf", bbox_inches="tight")
fig.savefig(OUT / f"{NAME}.png", dpi=250, bbox_inches="tight")
plt.close(fig)
pd.concat([ldf[ldf.set.isin([s for _, ls in LINES for _, s, _ in ls])].assign(panel="layers"),
           adf[adf.set.isin(T.keys() & {x for _, (_, d), fb in ATTN_SECTIONS for x in (d, *fb)})].assign(panel="attn")]).to_csv(OUT / f"{NAME}.csv", index=False)
