"""Figure aot_probes_laot2x2_content_acc: linear-probe accuracy, 2 x 2 panels (Pixels, DINOv3 L24, V-JEPA 2 L24,
Qwen3-VL L27), every evaluation set. Input: RESULTS/linear_probes/results_summary.csv"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "linear_probes/results_summary.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else FIGURES
NAME = "aot_probes_laot2x2_content_acc"
MODELS = {"Pixels": ("pixel", 0), "DINOv3": ("dinov3", 24), "V-JEPA 2": ("vjepa2", 24), "Qwen3-VL": ("qwen3vl", 27)}

import pandas as pd
df = pd.read_csv(SRC)
df = df[(df.probe == "concat") & df.set.isin(SETS)]
T = {(r.model, r.layer, r.set): (r.acc, r.ci_lo, r.ci_hi) for r in df.itertuples()}

os.makedirs(OUT, exist_ok=True)
fig, axes = plt.subplots(2, 2, sharey=True, figsize=(6.9, 3.9))
for i, (ax, (title, (m, l))) in enumerate(zip(axes.flat, MODELS.items())):
    draw_sections(fig, ax, title, lambda s: T[(m, l, s)], left_col=(i % 2 == 0))
fig.subplots_adjust(left=0.07, right=0.995, bottom=0.19, top=0.90, wspace=0.05, hspace=0.9)
fig.legend(handles=legend_handles(), loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.015),
           handlelength=1, handleheight=1, columnspacing=1.6)
fig.savefig(OUT / f"{NAME}.pdf", bbox_inches="tight")
fig.savefig(OUT / f"{NAME}.png", dpi=250, bbox_inches="tight")
plt.close(fig)
sel = list(MODELS.values())
df[[(m, l) in sel for m, l in zip(df.model, df.layer)]].to_csv(OUT / f"{NAME}.csv", index=False)
