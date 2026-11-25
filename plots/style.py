"""Shared figure style and the bar-chart panel used by the probe / VoE figures."""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import RESULTS, FIGURES

COL = dict(orig="#B4B9C0", lossless="#009E73", fwd="#1F78B4", bwd="#E9B824")
INK, MUTED = "#2B2F36", "#8A9099"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Ubuntu", "DejaVu Sans"], "axes.edgecolor": MUTED, "pdf.fonttype": 42, "ps.fonttype": 42})
W, G_IN, G_GRP, G_SEC = 0.8, 0.1, 0.6, 1.6     # bar width, gap fwd/bwd, gap between groups, gap between sections

# dataset sections of the probe / VoE bar charts: (label, (colour key, reference set), [(codec label, fwd set, bwd set)])
CODEC_LABELS = [("H.264/23", "h264"), ("H.264/35", "h264crf35"), ("H.265", "h265"), ("VP9", "vp9")]
SECTIONS = [("SSv2", ("orig", "ssv2_5k_native"), [("VP9", "ssv2_5k_vp9_fwd", "ssv2_5k_vp9_bwd")]),
            ("COCOCHAOS", ("lossless", "coco_lossless"), [(lab, f"coco_{c}_fwd", f"coco_{c}_bwd") for lab, c in CODEC_LABELS]),
            ("AoT-PPB", ("orig", "aot_native"), [("H.264/23", "aot_h264_fwd", "aot_h264_bwd")]),
            ("AoT-CF", ("lossless", "aotcf_lossless"), [("H.264/23", "aotcf_h264_fwd", "aotcf_h264_bwd")])]
SETS = [s for _, (_, o), cs in SECTIONS for s in [o] + [x for _, f, b in cs for x in (f, b)]]


def bar(ax, x, stat, color):
    """one bar (value, ci_lo, ci_hi) with its CI whisker"""
    v, lo, hi = stat
    ax.bar(x, v, W, color=color, zorder=3, lw=0)
    ax.errorbar(x, v, yerr=[[max(0, v - lo)], [max(0, hi - v)]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.3, capthick=0.6, zorder=4)


def chance_band(ax):
    """grey area below chance and a dashed line at 0.5"""
    ax.axhspan(0, 0.5, color="#F3F4F6", zorder=0)
    ax.axhline(0.5, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)


def legend_handles(fwd="re-encoded forward", bwd="re-encoded backward"):
    return [Patch(color=COL["orig"], label="original"), Patch(color=COL["lossless"], label="lossless"),
            Patch(color=COL["fwd"], label=fwd), Patch(color=COL["bwd"], label=bwd)]


def draw_sections(fig, ax, title, g, left_col):
    """bar panel over SECTIONS: reference bar, then a fwd/bwd pair per codec; g(set) -> (acc, ci_lo, ci_hi)"""
    chance_band(ax)
    ticks, labels, spans, cur = [], [], [], 0.0
    for sec, (dlab, ds), codecs in SECTIONS:
        x0 = cur
        bar(ax, cur, g(ds), COL[dlab])
        cur += W + G_GRP
        for codec, f, b in codecs:
            bar(ax, cur, g(f), COL["fwd"])
            bar(ax, cur + W + G_IN, g(b), COL["bwd"])
            ticks.append(cur + (W + G_IN) / 2)
            labels.append(re.sub(r"/(\d+)", r"$_\\mathregular{\1}$", codec))   # H.264/23 -> H.264 with subscript 23
            cur += 2 * W + G_IN + G_GRP
        spans.append((x0 - W / 2, cur - G_GRP - W / 2, sec))
        cur += G_SEC - G_GRP
    ax.set_xlim(-0.8, cur - G_SEC + 1.4)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, .5, 1])
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=30, ha="right", va="top", rotation_mode="anchor", fontsize=7.5, color=INK)
    ax.tick_params(length=0, pad=1.5)
    ax.tick_params(axis="y", labelsize=7, colors=MUTED, labelleft=left_col)
    ax.yaxis.grid(True, color="#E4E6EA", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold", color=INK, pad=3)
    if left_col:
        ax.set_ylabel("accuracy", fontsize=7.5, color=INK)
    # dataset names under the codec labels, with a line spanning each section
    tr = ax.get_xaxis_transform() + ScaledTranslation(0, -31 / 72, fig.dpi_scale_trans)
    for a, b, sec in spans:
        ax.plot([a + 0.1, b - 0.1], [0, 0], transform=tr, color=MUTED, lw=0.6, clip_on=False)
        ax.text((a + b) / 2, 0, sec, transform=tr + ScaledTranslation(0, -2 / 72, fig.dpi_scale_trans), ha="center", va="top", fontsize=7.5, color=INK)
