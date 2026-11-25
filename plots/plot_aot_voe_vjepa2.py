"""Figure aot_voe_laot_split_content_acc_vjepa2: V-JEPA 2 violation-of-expectation accuracy on every evaluation set
(single column, 3.25 in). Input: RESULTS/voe/voe_summary.csv"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "voe/voe_summary.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else FIGURES
NAME = "aot_voe_laot_split_content_acc_vjepa2"

import pandas as pd
df = pd.read_csv(SRC)
df = df[(df["agg"] == "mean") & (df.model == "vjepa2") & df.set.isin(SETS)]
T = {r.set: (r.acc, r.ci_lo, r.ci_hi) for r in df.itertuples()}

os.makedirs(OUT, exist_ok=True)
fig, ax = plt.subplots(figsize=(3.25, 2.1))
draw_sections(fig, ax, "V-JEPA 2", lambda s: T[s], left_col=True)
fig.subplots_adjust(left=0.115, right=0.995, bottom=0.26, top=0.76)
fig.legend(handles=legend_handles("re-encoded\nforward", "re-encoded\nbackward"), loc="upper center", ncol=4, frameon=False, fontsize=7.5,
           bbox_to_anchor=(0.5, 1.0), handlelength=1, handleheight=1, handletextpad=0.4, columnspacing=1.0)
fig.savefig(OUT / f"{NAME}.pdf")
fig.savefig(OUT / f"{NAME}.png", dpi=250)
df.to_csv(OUT / f"{NAME}.csv", index=False)
plt.close(fig)
