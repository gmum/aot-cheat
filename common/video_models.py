"""Clip-level backbones (DINOv3 per frame, V-JEPA 2 and the Qwen3-VL vision tower on 16-frame clips).

Each wrapper hooks the output of the requested transformer blocks (layer l = output of block l, 1-based)
and runs a clip twice: as decoded and time-flipped, so a probe can compare both presentations.
"""
import json, os
import torch
import torch.nn as nn

from common.data import NF, IN_MEAN, IN_STD, HALF, prep

DEV = "cuda"
VJEPA2_REPO = "facebook/vjepa2-vitl-fpc64-256"
DINOV3_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
QWEN_REPO = "Qwen/Qwen3-VL-8B-Instruct"


def find_blocks(model):
    """the longest nn.ModuleList with >= 6 entries = the stack of transformer blocks"""
    best = None
    for mod in model.modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 6 and (best is None or len(mod) > len(best)):
            best = mod
    return best


class Hooked:
    """registers forward hooks that store the output of blocks `layers` in self.out[l]"""

    def __init__(self, model, layers):
        self.m, self.layers, self.out = model, layers, {}
        blocks = find_blocks(model)
        for l in layers:
            blocks[l - 1].register_forward_hook(self._hook(l))

    def _hook(self, l):
        def f(mod, inp, out):
            self.out[l] = out[0] if isinstance(out, (tuple, list)) else out
        return f


class Dinov3(Hooked):
    """image model applied to each of the 16 frames separately (224x224, patch 16 -> 196 patch tokens)"""
    dim = 1024

    def __init__(self, layers):
        import transformers as T
        super().__init__(T.AutoModel.from_pretrained(DINOV3_REPO, dtype=torch.bfloat16).to(DEV, torch.bfloat16).eval(), layers)

    @torch.no_grad()
    def __call__(self, xs):
        """list of (T, H, W, 3) uint8 clips -> {l: (B, NF, D)} patch-token mean per frame.
        The flipped presentation is the same features in reverse frame order (made by the probe code)."""
        p_ = torch.cat([prep(x, ("square", 224), None, "bilinear", IN_MEAN, IN_STD, torch.bfloat16) for x in xs])
        self.out = {}
        self.m(pixel_values=p_)
        return {l: self.out[l][:, -196:].float().mean(1).view(len(xs), NF, -1).half().cpu() for l in self.layers}


class VideoTower(Hooked):
    """video model on 16 frames -> 8 tubelets (2 frames each) x 256 spatial tokens"""
    pre = None

    def _forward(self, q):
        raise NotImplementedError

    @torch.no_grad()
    def tokens(self, xs):
        """{l: (tokens as decoded, tokens time-flipped)}, each (B, 8 * 256, D) on the GPU, model dtype"""
        p_ = torch.stack([prep(x, *self.pre) for x in xs])
        res = {l: [] for l in self.layers}
        for q in (p_, p_.flip(1)):
            self.out = {}
            self._forward(q)
            for l in self.layers:
                res[l].append(self.out[l].reshape(len(xs), -1, self.out[l].shape[-1])[:, -8 * 256:])
        return {l: tuple(v) for l, v in res.items()}

    @torch.no_grad()
    def __call__(self, xs):
        """{l: (B, 2, 8, D)} spatial mean per tubelet; index 1 of dim 1 = time-flipped input"""
        tok = self.tokens(xs)
        return {l: torch.stack([t.float().view(len(xs), 8, 256, -1).mean(2).half().cpu() for t in v], 1) for l, v in tok.items()}


class VJepa2(VideoTower):
    """V-JEPA 2 ViT-L encoder (predictor skipped), short side 292 -> centre crop 256"""
    dim = 1024
    pre = (("short", 292), 256, "bilinear", IN_MEAN, IN_STD, torch.float16)

    def __init__(self, layers):
        import transformers as T
        super().__init__(T.VJEPA2Model.from_pretrained(VJEPA2_REPO, dtype=torch.float16).to(DEV, torch.float16).eval(), layers)

    def _forward(self, q):
        self.m(pixel_values_videos=q, skip_predictor=True)


def load_qwen_vision(repo, dtype):
    """only the vision tower of a Qwen3-VL checkpoint (weights under '.visual.'), SDPA attention"""
    import transformers as T
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    d = os.path.dirname(hf_hub_download(repo, "config.json"))
    vc = json.load(open(f"{d}/config.json"))["vision_config"]
    cfg = T.Qwen3VLVisionConfig(**{k: v for k, v in vc.items() if k not in ("model_type", "dtype")})
    cfg._attn_implementation = "sdpa"
    m = T.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel._from_config(cfg, dtype=dtype)
    wm = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))["weight_map"]
    sd = {}
    for f in sorted({v for k, v in wm.items() if ".visual." in k}):
        with safe_open(hf_hub_download(repo, f), "pt") as fh:
            for k in fh.keys():
                if ".visual." in k:
                    sd[k.split(".visual.", 1)[1]] = fh.get_tensor(k)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return m.to(dtype)


def qwen_patchify_video(x, ps, tps=2, ms=2):
    """(B, T, C, H, W) -> flat patch sequence in Qwen's order (temporal patch 2, 2x2 spatial merge) + grid_thw"""
    B, T, C, H, W = x.shape
    gh, gw, gt = H // ps, W // ps, T // tps
    v = x.reshape(B, gt, tps, C, gh // ms, ms, ps, gw // ms, ms, ps)
    v = v.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).reshape(B * gt * gh * gw, C * tps * ps * ps)
    return v, torch.tensor([[gt, gh, gw]] * B, device=x.device)


class Qwen3VL(VideoTower):
    """Qwen3-VL-8B vision tower, short side 256 -> centre crop 256"""
    pre = (("short", 256), 256, "bicubic", HALF, HALF, torch.float16)

    def __init__(self, layers):
        super().__init__(load_qwen_vision(QWEN_REPO, torch.float16).to(DEV, torch.float16).eval(), layers)
        self.dim = self.m.config.hidden_size

    def _forward(self, q):
        self.m(*qwen_patchify_video(q, 16))


NETS = {"dinov3": Dinov3, "vjepa2": VJepa2, "qwen3vl": Qwen3VL}
