"""Shared data code: evaluation-set definitions, codec settings, video/frame readers,
model input preprocessing, frame metrics (pixel cues, PSNR, SSIM) and the bootstrap CI.

Clip-level sets (used by the probe and VoE experiments). Every row of a set is a dict
    {set, vid, path, fwd, [src]}
where `fwd` says whether the content plays forward when the file is decoded as stored, and
`src` (only for re-encoded sets) is the input the file is encoded from.

    ssv2_train                       SSv2 train, 20% stratified by class (probe training set)
    ssv2_5k_native                   SSv2 validation, 5k stratified (original VP9 files)
    ssv2_5k_vp9_{fwd,bwd}            the same clips re-encoded (two-pass VP9), forward / reversed
    coco_lossless                    COCOCHAOS PNG frames
    coco_<codec>_{fwd,bwd}           COCOCHAOS encoded forward / reversed, codec in CODECS
    aot_native                       AoT-PPB original videos
    aot_h264_{fwd,bwd}               AoT-PPB re-encoded with H.264, forward / reversed
    aotcf_lossless                   AoT-CF iPhone JPG frames
    aotcf_h264_{fwd,bwd}             AoT-CF (resized to PNG) encoded with H.264, forward / reversed
"""
import glob, json, os, subprocess, time
from multiprocessing import Pool
import av
import cv2
import numpy as np
import pandas as pd
import scipy.fft as sfft
import torch
import torch.nn.functional as F

from common.config import *

NF = 16          # frames sampled uniformly per clip
SEED = 0
FPS = 24         # frame rate used when encoding image sequences

# ---------------------------------------------------------------- codec settings
CODECS = ["h264", "h264crf35", "h265", "vp9"]
EXT = {"h264": "mp4", "h264crf35": "mp4", "h265": "mp4", "vp9": "webm"}
ENCODE = {"h264": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "6"],
          "h265": ["-c:v", "libx265", "-pix_fmt", "yuv420p", "-x265-params", "log-level=error:frame-threads=5"],
          "vp9": ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-threads", "4"]}
ENCODE["h264crf35"] = ENCODE["h264"] + ["-crf", "35"]   # H.264 default is CRF 23
# SSv2 re-encode: two-pass VP9 at the bit rate of the original file (see encode_job)
SSV2_VP9 = ["-c:v", "libvpx-vp9", "-g", "9999", "-keyint_min", "9999", "-auto-alt-ref", "1", "-lag-in-frames", "25",
            "-deadline", "good", "-cpu-used", "1", "-threads", "4"]
FF = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error"]

# normalisation constants for model inputs
IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HALF = (0.5, 0.5, 0.5)

TRAIN_SET = "ssv2_train"
EVAL_SETS = (["ssv2_5k_native", "ssv2_5k_vp9_fwd", "ssv2_5k_vp9_bwd", "coco_lossless"]
             + [f"coco_{c}_{d}" for c in CODECS for d in ("fwd", "bwd")]
             + ["aot_native", "aot_h264_fwd", "aot_h264_bwd", "aotcf_lossless", "aotcf_h264_fwd", "aotcf_h264_bwd"])
BIG_SETS = {"aotcf_lossless"}   # 12 MP frames: read with batch size 2 and 2 workers to fit in memory


# ---------------------------------------------------------------- SSv2 manifests
def _strat(df, frac, seed):
    """stratified (by label) random subset with fraction `frac`, at least one clip per class"""
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in df.groupby("label", sort=True):
        keep += list(rng.choice(g.index.values, size=max(1, int(round(frac * len(g)))), replace=False))
    return df.loc[sorted(keep)]


def _ssv2_split(fn):
    """official SSv2 split file -> DataFrame(vid, path, label)"""
    tmpl = json.load(open(f"{SSV2}/labels/labels.json"))
    d = pd.DataFrame(json.load(open(f"{SSV2}/labels/{fn}")))
    lab = d.template.str.replace("[", "", regex=False).str.replace("]", "", regex=False).map(tmpl).astype(int)
    return pd.DataFrame({"vid": d.id.astype(str), "path": SSV2 + "/20bn-something-something-v2/" + d.id.astype(str) + ".webm", "label": lab})


def ensure_manifests(out=MANIFESTS):
    """ssv2_train.csv = 20% of train, ssv2_5k.csv = 5000 of validation (both stratified, seed 0)"""
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(f"{out}/ssv2_train.csv"):
        _strat(_ssv2_split("train.json"), 0.2, SEED).to_csv(f"{out}/ssv2_train.csv", index=False)
    if not os.path.exists(f"{out}/ssv2_5k.csv"):
        va = _ssv2_split("validation.json")
        _strat(va, 5000 / len(va), SEED).to_csv(f"{out}/ssv2_5k.csv", index=False)


def _manifest(name):
    ensure_manifests()
    return pd.read_csv(f"{MANIFESTS}/{name}.csv", dtype={"vid": str})


# ---------------------------------------------------------------- clip-level sets
def coco_ids():
    return sorted(os.listdir(COCO))


def aotcf_shots():
    return pd.read_csv(f"{AOT_CF}/shots.csv").shot.tolist()


def set_rows(name):
    """list of rows {set, vid, path, fwd, [src]} of an evaluation / training set (see module docstring)"""
    if name == "ssv2_train":
        m = _manifest("ssv2_train")
        return [dict(set=name, vid=v, path=p, fwd=True) for v, p in zip(m.vid, m.path)]
    if name.startswith("ssv2_5k_"):
        m = _manifest("ssv2_5k")
        if name == "ssv2_5k_native":
            return [dict(set=name, vid=v, path=p, fwd=True) for v, p in zip(m.vid, m.path)]
        d = name.split("_")[-1]
        return [dict(set=name, vid=v, path=f"{ENC}/ssv2_vp9/{d}/{v}.webm", fwd=d == "fwd", src=p) for v, p in zip(m.vid, m.path)]
    if name == "coco_lossless":
        return [dict(set=name, vid=s, path=f"{COCO}/{s}", fwd=True) for s in coco_ids()]
    if name.startswith("coco_"):
        _, c, d = name.split("_")
        sub = f"{'rev_' if d == 'bwd' else ''}{c}"
        return [dict(set=name, vid=s, path=f"{ENC}/cocochaos/{sub}/{s}.{EXT[c]}", fwd=d == "fwd", src=f"{COCO}/{s}") for s in coco_ids()]
    if name == "aotcf_lossless":
        return [dict(set=name, vid=s, path=f"{AOT_CF}/{s}", fwd=True) for s in aotcf_shots()]
    if name.startswith("aotcf_"):
        _, c, d = name.split("_")
        sub = f"{'rev_' if d == 'bwd' else ''}{c}"
        # encoder input: the JPG frames resized to PNG (made by datasets/make_encodes.py)
        return [dict(set=name, vid=s, path=f"{ENC}/aot_cf/{sub}/{s}.{EXT[c]}", fwd=d == "fwd", src=f"{ENC}/aot_cf_png/{s}") for s in aotcf_shots()]
    fs = sorted(glob.glob(f"{AOT_PPB}/*.mp4"))
    if name == "aot_native":
        return [dict(set=name, vid=os.path.basename(f)[:-4], path=f, fwd=True) for f in fs]
    if name in ("aot_h264_fwd", "aot_h264_bwd"):
        d = name.split("_")[-1]
        return [dict(set=name, vid=os.path.basename(f)[:-4], path=f"{ENC}/aot_h264/{d}/{os.path.basename(f)}", fwd=d == "fwd", src=f) for f in fs]
    raise ValueError(name)


# ---------------------------------------------------------------- encoding of clip-level sets
def _run_ff(cmd, out):
    """run an ffmpeg command writing to a temp file, then move it into place (no partial outputs)"""
    tmp = out + ".tmp" + os.path.splitext(out)[1]
    subprocess.run(cmd + [tmp], check=True)
    os.replace(tmp, out)


def encode_job(job):
    """job = (kind, src, out, direction). Backward versions reverse the frames before encoding."""
    kind, src, out, d = job
    if os.path.exists(out):
        return 0.0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time()
    rev = ["-vf", "reverse"] if d == "bwd" else []
    if kind in ("coco", "aotcf"):
        # PNG sequence -> codec named by the output folder (rev_<codec> for reversed)
        codec = os.path.basename(os.path.dirname(out)).replace("rev_", "")
        _run_ff(FF + ["-framerate", str(FPS), "-i", f"{src}/%05d.png"] + rev + ENCODE[codec], out)
    elif kind == "aot":
        _run_ff(FF + ["-i", src, "-an"] + rev + ENCODE["h264"], out)
    elif kind == "ssv2":
        # two-pass VP9 at the bit rate of the original SSv2 file
        log = f"{out}.passlog"
        br = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=bit_rate", "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip()
        enc = SSV2_VP9 + ["-b:v", str(int(float(br)))]
        subprocess.run(FF + ["-i", src, "-an"] + rev + enc + ["-pass", "1", "-passlogfile", log, "-f", "null", "/dev/null"], check=True)
        _run_ff(FF + ["-i", src, "-an"] + rev + enc + ["-pass", "2", "-passlogfile", log], out)
        for x in glob.glob(log + "*"):
            os.remove(x)
    return time.time() - t0


def encode_jobs(rows):
    """encode jobs for the rows of a re-encoded set (rows without `src` are skipped)"""
    return [(r["set"].split("_")[0], r["src"], r["path"], "fwd" if r["fwd"] else "bwd") for r in rows if "src" in r]


def ensure_reencodes(names, workers=4, limit=None):
    """encode every missing file of the given sets (first `limit` rows of each)"""
    jobs = [j for n in names for j in encode_jobs(set_rows(n)[:limit]) if not os.path.exists(j[2])]
    if jobs:
        t0 = time.time()
        with Pool(workers) as pool:
            pool.map(encode_job, jobs, chunksize=1)
        print("encoded", len(jobs), "files", round(time.time() - t0, 1), "s", flush=True)


# ---------------------------------------------------------------- Xiph clips (frame-level experiments)
def xiph_clips():
    """clips.csv (clip, film, n, ...), Big Buck Bunny ("bbb") clips first, then Elephants Dream ("ed")"""
    c = pd.read_csv(f"{XIPH}/clips.csv")
    return pd.concat([g for _, g in c.groupby("film", sort=True)]).reset_index(drop=True)


def xiph_seq(clip, d="fwd"):
    """PNG sequence of a clip; the backward sequence is a folder of symlinks in reverse order"""
    if d == "fwd":
        return f"{XIPH}/{clip}"
    s = f"{DATA}/xiph_bwd/{clip}"
    if not os.path.isdir(s):
        fs = sorted(glob.glob(f"{XIPH}/{clip}/*.png"))
        os.makedirs(s + ".tmp", exist_ok=True)
        for i, f in enumerate(fs[::-1]):
            os.symlink(f, f"{s}.tmp/{i + 1:05d}.png")
        os.replace(s + ".tmp", s)
    return s


def xiph_enc_path(codec, clip, d):
    """full-clip Xiph encode, forward or reversed content"""
    return f"{ENC}/xiph/{codec}/{clip}_{d}.{EXT[codec]}"


def xiph_chop_path(codec, clip, k):
    """forward Xiph encode that starts at sampled frame k (the frames before it are dropped)"""
    return f"{ENC}/xiph_chop/{codec}/{clip}_k{k:02d}.{EXT[codec]}"


# ---------------------------------------------------------------- reading clips
def sample_idx(n, k=NF):
    """k frame indices spread uniformly over n frames (first and last included)"""
    return np.round(np.linspace(0, n - 1, k)).astype(int)


YUV8 = {"yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv444p", "yuvj444p", "yuv411p", "yuvj411p", "gray"}


def y_plane(fr):
    """8-bit luma plane of a decoded frame (as stored, without any colour conversion)"""
    if fr.format.name not in YUV8:
        fr = fr.reformat(format="yuv420p")
    p = fr.planes[0]
    return np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[:, :p.width].copy()


def count_packets(path):
    with av.open(path) as c:
        s = c.streams.video[0]
        return sum(1 for pk in c.demux(s) if pk.size > 0)


def read_video(path, k=NF):
    """decode k uniformly sampled frames -> {n, rgb (k, H, W, 3), y (k luma planes)}.
    The frame count comes from the packets; if decoding yields a different count, sample again with that count."""
    n = count_packets(path)
    for _ in range(2):
        if n < k:
            return None
        idx = sample_idx(n, k)
        pos = {}
        for j, i in enumerate(idx):
            pos.setdefault(int(i), []).append(j)
        ys, rgbs = [None] * k, [None] * k
        m = 0
        with av.open(path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            for fr in c.decode(s):
                if m in pos:
                    y, r = y_plane(fr), fr.to_ndarray(format="rgb24")
                    for j in pos[m]:
                        ys[j], rgbs[j] = y, r
                m += 1
        if m == n:
            break
        n = m
    if any(y is None for y in ys):
        return None
    return {"n": n, "rgb": np.stack(rgbs), "y": ys}


def rgb_to_y601(rgb):
    """BT.601 limited-range luma of RGB frames (what a yuv420p encode would see)"""
    rgb = rgb.astype(np.float32)
    return 16.0 + (65.481 * rgb[..., 0] + 128.553 * rgb[..., 1] + 24.966 * rgb[..., 2]) / 255.0


def read_pngs(d, k=NF):
    """k uniformly sampled frames of a folder of PNGs (or JPGs; cv2 applies the EXIF orientation)"""
    fs = sorted(glob.glob(f"{d}/*.png")) or sorted(glob.glob(f"{d}/*.[jJ][pP][gG]"))
    if len(fs) < k:
        return None
    rgb = [cv2.cvtColor(cv2.imread(fs[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for i in sample_idx(len(fs), k)]
    return {"n": len(fs), "rgb": np.stack(rgb), "y": [np.round(rgb_to_y601(x)).astype(np.uint8) for x in rgb]}


def read_clip(path):
    """frame folder or video file -> read_pngs / read_video; None if unreadable or too short"""
    try:
        return read_pngs(path) if os.path.isdir(path) else read_video(path)
    except Exception:
        return None


class ClipSet(torch.utils.data.Dataset):
    """rows -> {row, ok, rgb, n, [extra]}; `extra(v)` computes additional per-clip features in the worker"""

    def __init__(self, rows, extra=None):
        self.rows, self.extra = rows, extra

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        v = read_clip(r["path"])
        if v is None:
            return {"row": r, "ok": False}
        out = {"row": r, "ok": True, "rgb": v["rgb"], "n": v["n"]}
        if self.extra is not None:
            out["extra"] = self.extra(v)
        return out


def loader(rows, bs=8, workers=4, extra=None):
    """batches are plain lists of ClipSet items (clips can have different sizes)"""
    return torch.utils.data.DataLoader(ClipSet(rows, extra), batch_size=bs, num_workers=workers, collate_fn=lambda b: b,
                                       prefetch_factor=4 if workers else None)


def prep(x, resize, crop, interp, mean, std, dtype):
    """x: (T, H, W, 3) uint8 tensor -> (T, 3, s, s) normalized.
    resize = ("short", s): short side to s; ("square", s): both sides to s. Then an optional centre crop."""
    x = x.permute(0, 3, 1, 2).float()
    h, w = x.shape[-2:]
    kind, s = resize
    if kind == "short":
        nh, nw = (s, int(s * w / h)) if h <= w else (int(s * h / w), s)
    else:
        nh, nw = s, s
    x = F.interpolate(x, size=(nh, nw), mode=interp, antialias=True, align_corners=False)
    if crop:
        t, l = (nh - crop) // 2, (nw - crop) // 2
        x = x[..., t:t + crop, l:l + crop]
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    sd = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return ((x.clamp(0, 255) / 255.0 - m) / sd).to(dtype)


# ---------------------------------------------------------------- frame metrics
_MASK = {}


def _band(h, w):
    """(high-band mask, rfft2 symmetry weights) for an h x w image; high band = radial frequency >= 0.75 of Nyquist"""
    if (h, w) not in _MASK:
        fy = np.fft.fftfreq(h)[:, None]
        fx = np.fft.rfftfreq(w)[None, :]
        rb = np.sqrt(fy ** 2 + fx ** 2) / np.sqrt(0.5)
        wt = np.full(rb.shape, 2.0)   # rfft2 keeps half the spectrum: count interior columns twice
        wt[:, 0] = 1.0
        if w % 2 == 0:
            wt[:, -1] = 1.0
        _MASK[(h, w)] = (rb >= 0.75, wt)
    return _MASK[(h, w)]


PIX = ["grid4_x", "lap_var", "band7"]


def pixel_metrics(y):
    """three no-reference codec cues of a luma plane:
    grid4_x  periodicity: column profile of |horizontal 2nd derivative| folded with period 4, max / mean (block edges)
    lap_var  log variance of the Laplacian (sharpness)
    band7    log share of spectral power in the high band (fine detail)"""
    y = np.asarray(y, np.float32)
    h, w = y.shape
    d2x = np.abs(y[:, :-2] - 2 * y[:, 1:-1] + y[:, 2:]).mean(axis=0)
    n = (len(d2x) // 4) * 4
    prof = d2x[:n].reshape(-1, 4).mean(axis=0)
    hi, wt = _band(h, w)
    pw = np.abs(sfft.rfft2(y - y.mean())) ** 2 * wt
    tot = pw.sum() + 1e-8
    return np.array([prof.max() / (prof.mean() + 1e-8),
                     np.log(cv2.Laplacian(y, cv2.CV_32F).var() + 1e-8),
                     np.log(pw[hi].sum() / tot + 1e-12)], np.float32)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)))


def ssim(a, b):
    """SSIM with an 11x11 Gaussian window (sigma 1.5), 5 px border excluded"""
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cab = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(s[5:-5, 5:-5].mean())


def ref_y(seq, n, w, h):
    """luma planes of the first n frames of a PNG sequence, converted to yuv420p by ffmpeg (the encoders' input)"""
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-framerate", str(FPS), "-start_number", "1", "-i", f"{seq}/%05d.png",
           "-frames:v", str(n), "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
    a = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.uint8)
    fs = w * h * 3 // 2
    return [a[i * fs:i * fs + w * h].reshape(h, w) for i in range(len(a) // fs)]


def ptype(fr):
    """picture type of a decoded frame as 'I' / 'P' / 'B' (works across PyAV versions)"""
    t = fr.pict_type
    if isinstance(t, str):
        return t
    return t.name if hasattr(t, "name") else {1: "I", 2: "P", 3: "B"}.get(int(t), "?")


def pkt_sizes(path):
    """compressed size in bytes of every frame, in display order"""
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pkt_size", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return [int(x.split(",")[0]) for x in r.stdout.split() if x.strip()]


# ---------------------------------------------------------------- statistics
def boot_ci(hits, n_boot=1000, seed=0):
    """95% percentile CI of the mean; hits (clips, k): a clip's k values are resampled together"""
    h = np.asarray(hits, float).reshape(len(hits), -1)
    rng = np.random.default_rng(seed)
    m = [np.nanmean(h[rng.integers(0, len(h), len(h))]) for _ in range(n_boot)]
    return tuple(np.percentile(m, [2.5, 97.5]))
