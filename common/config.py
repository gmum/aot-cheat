"""All paths and tool locations in one place.

Layout:
  cleaned/data/raw/        codec-free / original inputs, copied in once (never written by the code)
      xiph/<clip>/%05d.png       Xiph clips (Big Buck Bunny + Elephants Dream, 360p), forward order, clips.csv
      cocochaos/<id>/%05d.png    COCOCHAOS lossless clips
      aot_cf/<shot>/IMG_*.JPG    AoT-CF (codec-free iPhone bursts), shots.csv lists the shots
      aot_ppb/<vid>.mp4          AoT-PPB original videos
  cleaned/data/            everything the dataset scripts generate (manifests, re-encodes)
  OUTPUTS                  embeddings, experiment results and figures (outside the code folder)
SSv2 is too large to copy and is read from its shared location.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CVPR_DATA", ROOT / "data"))
RAW = DATA / "raw"
OUTPUTS = Path(os.environ.get("CVPR_OUT", ROOT.parent / "outputs"))

# raw inputs
XIPH = RAW / "xiph"
COCO = RAW / "cocochaos"
AOT_CF = RAW / "aot_cf"
AOT_PPB = RAW / "aot_ppb"
SSV2 = "/path/to/something-something-v2"

# generated data
MANIFESTS = DATA / "manifests"
ENC = DATA / "encoded"

# results
EMB = OUTPUTS / "embeddings"
RESULTS = OUTPUTS / "results"
FIGURES = OUTPUTS / "figures"

# python env + ffmpeg. CVPR_FF_BIN can point at a node-local copy of ffmpeg/ffprobe
# (launching them from NFS is very slow on some nodes); the output is identical.
ENV = "/path/to/python/env/bin"
FFBIN = os.environ.get("CVPR_FF_BIN", ENV)
FFMPEG, FFPROBE = f"{FFBIN}/ffmpeg", f"{FFBIN}/ffprobe"
