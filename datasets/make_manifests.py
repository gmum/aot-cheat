"""SSv2 manifests: data/manifests/ssv2_train.csv (20% of train, stratified by class, seed 0; probe training set)
and data/manifests/ssv2_5k.csv (5000 validation clips, stratified, seed 0).

usage: python datasets/make_manifests.py [--out DIR]
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import ensure_manifests, MANIFESTS

p = argparse.ArgumentParser()
p.add_argument("--out", default=str(MANIFESTS))
args = p.parse_args()
ensure_manifests(args.out)
print("manifests in", args.out)
