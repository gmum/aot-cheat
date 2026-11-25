"""Single-frame encoders for the frame-quality (T2) experiment: 12 image / video / VLM backbones.

FrameEncoder(name)(x) maps a batch of RGB frames (N, H, W, 3) uint8 to {layer: (N, D)}, the spatial mean of the
output of a block at about 1/3 depth ("third") and of the last block ("last"). Video models see the frame repeated
over time.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.video_models import find_blocks, load_qwen_vision

IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
HALF = (0.5, 0.5, 0.5)
ZERO, ONE = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)

# kind: image (ViT on one frame), video (frame repeated `single_t` times), cnn, special (own forward / pooling)
# resize/crop/interp/mean/std: preprocessing as each model card specifies
# layers: explicit (third, last) block indices; otherwise third = round(depth / 3), last = depth (all ViTs here have 24 blocks)
MODELS = {
    "dinov3": dict(repo="facebook/dinov3-vitl16-pretrain-lvd1689m", kind="image", patch=16, resize=("square", 224), crop=None, interp="bilinear", mean=IN_MEAN, std=IN_STD),
    "vjepa2": dict(repo="facebook/vjepa2-vitl-fpc64-256", kind="video", patch=16, tubelet=2, single_t=2, resize=("short", 292), crop=256, interp="bilinear", mean=IN_MEAN, std=IN_STD),
    "mae": dict(repo="facebook/vit-mae-large", kind="image", patch=16, resize=("square", 224), crop=None, interp="bilinear", mean=IN_MEAN, std=IN_STD),
    "videomae2": dict(repo="OpenGVLab/VideoMAEv2-Large", kind="video", patch=16, tubelet=2, single_t=16, resize=("short", 224), crop=224, interp="bilinear", mean=IN_MEAN, std=IN_STD),
    "clip": dict(repo="openai/clip-vit-large-patch14", kind="image", patch=14, resize=("short", 224), crop=224, interp="bicubic", mean=CLIP_MEAN, std=CLIP_STD),
    "siglip": dict(repo="google/siglip-large-patch16-256", kind="image", patch=16, resize=("square", 256), crop=None, interp="bicubic", mean=HALF, std=HALF),
    "vgg16": dict(repo="torchvision:vgg16:IMAGENET1K_V1", kind="cnn", layers=[4, 13], resize=("short", 256), crop=224, interp="bilinear", mean=IN_MEAN, std=IN_STD),
    "convnext_l": dict(repo="facebook/convnext-large-224-22k-1k", kind="cnn", layers=[12, 36], resize=("short", 256), crop=224, interp="bicubic", mean=IN_MEAN, std=IN_STD),
    "vjepa21": dict(repo="apiantonio/vjepa2.1-vit-large-384", rev="d6cfdbdd818754f22eaa72e5320d97724765f099", kind="image", patch=16, resize=("short", 384), crop=384,
                    interp="bilinear", mean=IN_MEAN, std=IN_STD),
    "videoprism": dict(repo="MHRDYN7/videoprism-large-f8r288", kind="special", patch=18, single_t=8, layers=[8, 28], resize=("square", 288), crop=None, interp="bilinear", mean=ZERO, std=ONE),
    "qwen3vl": dict(repo="Qwen/Qwen3-VL-8B-Instruct", kind="special", patch=16, layers=[9, 27], resize=("short", 256), crop=256, interp="bicubic", mean=HALF, std=HALF),
    "internvideo3": dict(repo="yanziang/InternVideo3-8B-Instruct", kind="special", patch=16, layers=[9, 27], resize=("short", 256), crop=256, interp="bicubic", mean=HALF, std=HALF),
}
LABEL = {"vgg16": "VGG-16", "convnext_l": "ConvNeXt-L", "videoprism": "VideoPrism-L", "qwen3vl": "Qwen3-VL", "internvideo3": "InternVideo3",
         "vjepa21": "V-JEPA 2.1", "vjepa2": "V-JEPA2", "clip": "CLIP", "dinov3": "DINOv3", "mae": "MAE", "siglip": "SigLIP", "videomae2": "VideoMAEv2"}
DTYPE = {"dinov3": torch.bfloat16}   # all others run in float16


def depth_layers(name):
    """{"third": block index at ~1/3 depth, "last": last block} (1-based)"""
    if "layers" in MODELS[name]:
        return dict(zip(("third", "last"), MODELS[name]["layers"]))
    d = 24
    return {"third": round(d / 3), "last": d}


def qwen_patchify(x, ps, tps=2, ms=2):
    """single frames (B, C, H, W) -> Qwen patch sequence; the frame fills both slots of a temporal patch"""
    B, C, H, W = x.shape
    gh, gw = H // ps, W // ps
    v = x[:, None, None].expand(-1, 1, tps, -1, -1, -1).reshape(B, 1, tps, C, gh // ms, ms, ps, gw // ms, ms, ps)
    v = v.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).reshape(B * gh * gw, C * tps * ps * ps)
    return v, torch.tensor([[1, gh, gw]] * B, device=x.device)


# ---------------------------------------------------------------- VideoMAEv2 (remote code, loaded without timm/easydict)
def _sdpa_videomae2(self, x):
    """drop-in for VideoMAEv2 Attention.forward using scaled_dot_product_attention"""
    B, N, C = x.shape
    qkv_bias = None
    if self.q_bias is not None:
        qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
    qkv = F.linear(x, self.qkv.weight, qkv_bias).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=self.scale)
    return self.proj(x.transpose(1, 2).reshape(B, N, -1))


def _stub_modules():
    """minimal stand-ins for the easydict / timm imports of the VideoMAEv2 modelling file (inference only)"""
    import types
    e = types.ModuleType("easydict")
    e.EasyDict = dict
    t, l = types.ModuleType("timm"), types.ModuleType("timm.layers")
    l.drop_path = lambda x, drop_prob=0.0, training=False: x
    l.to_2tuple = lambda x: tuple(x) if isinstance(x, (tuple, list)) else (x, x)
    l.trunc_normal_ = nn.init.trunc_normal_
    t.layers = l
    return {"easydict": e, "timm": t, "timm.layers": l}


def _load_videomae2(repo, dtype):
    import sys, types, importlib, json
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    d = os.path.dirname([hf_hub_download(repo, f) for f in ("config.json", "modeling_config.py", "modeling_videomaev2.py", "model.safetensors")][0])
    if "vmae2pkg" not in sys.modules:
        pkg = types.ModuleType("vmae2pkg")
        pkg.__path__ = [d]
        sys.modules["vmae2pkg"] = pkg
    stubs = {k: v for k, v in _stub_modules().items() if k not in sys.modules}
    sys.modules.update(stubs)
    try:
        mod = importlib.import_module("vmae2pkg.modeling_videomaev2")
    finally:
        for k in stubs:
            sys.modules.pop(k, None)
    mc = dict(json.load(open(f"{d}/config.json"))["model_config"])
    m = mod.VisionTransformer(**mc)
    sd = {k[len("model."):]: v for k, v in load_file(f"{d}/model.safetensors").items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not [k for k in missing if k != "pos_embed"] and not unexpected, (missing, unexpected)
    for mod_ in m.modules():
        if type(mod_).__name__ == "Attention" and hasattr(mod_, "qkv"):
            mod_.forward = _sdpa_videomae2.__get__(mod_)
    return m.to(dtype)


def load_backbone(name, device="cuda", dtype=None):
    import transformers as T
    dtype = dtype or DTYPE.get(name, torch.float16)
    cfg = MODELS[name]
    r = cfg["repo"]
    if name == "dinov3":
        m = T.AutoModel.from_pretrained(r, dtype=dtype)
    elif name == "vjepa2":
        m = T.VJEPA2Model.from_pretrained(r, dtype=dtype)
    elif name == "mae":
        c = T.ViTMAEConfig.from_pretrained(r)
        c.mask_ratio = 0.0                      # no masking: encode every patch
        m = T.ViTMAEModel.from_pretrained(r, config=c, dtype=dtype)
    elif name == "videomae2":
        m = _load_videomae2(r, dtype)
    elif name == "clip":
        m = T.CLIPVisionModel.from_pretrained(r, dtype=dtype)
    elif name == "siglip":
        m = T.SiglipVisionModel.from_pretrained(r, dtype=dtype)
    elif r.startswith("torchvision:"):
        import torchvision
        _, arch, w = r.split(":")
        m = getattr(torchvision.models, arch)(weights=w)
    elif name == "convnext_l":
        m = T.ConvNextModel.from_pretrained(r, dtype=dtype)
    elif name == "vjepa21":
        m = T.AutoModel.from_pretrained(r, revision=cfg["rev"], trust_remote_code=True, dtype=dtype)
    elif name == "videoprism":
        m = T.VideoPrismVisionModel.from_pretrained(r, dtype=dtype)
    elif name in ("qwen3vl", "internvideo3"):
        m = load_qwen_vision(r, dtype)
    return m.to(device=device, dtype=dtype).eval()


def blocks_of(name, model):
    """the list of blocks whose outputs are hooked (block l = blocks[l - 1])"""
    if name == "vgg16":
        return [mod for mod in model.features if isinstance(mod, nn.ReLU)]
    if name == "convnext_l":
        return [b for s in model.encoder.stages for b in s.layers]
    if name == "videoprism":
        return list(model.spatial_layers) + list(model.temporal_layers)
    return find_blocks(model)


class FrameEncoder:
    """single-frame embeddings, (N, H, W, 3) uint8 -> {layer: (N, D)} mean over space of the block output"""

    def __init__(self, name, device="cuda", dtype=None):
        dtype = dtype or DTYPE.get(name, torch.float16)
        self.name, self.cfg, self.device, self.dtype = name, MODELS[name], device, dtype
        self.model = load_backbone(name, device, dtype)
        self.blocks = blocks_of(name, self.model)
        self.depth = len(self.blocks)
        self.layers = list(depth_layers(name).values())
        self.mean = torch.tensor(self.cfg["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.cfg["std"], device=device).view(1, 3, 1, 1)
        self._out = {}
        for l in self.layers:
            self.blocks[l - 1].register_forward_hook(self._hook(l))

    def _hook(self, l):
        def f(mod, inp, out):
            self._out[l] = out[0] if isinstance(out, (tuple, list)) else out
        return f

    def prep(self, x):
        """resize (short side or square), centre crop, normalise"""
        x = x.permute(0, 3, 1, 2).float()
        h, w = x.shape[-2:]
        kind, s = self.cfg["resize"]
        nh, nw = ((s, int(s * w / h)) if h <= w else (int(s * h / w), s)) if kind == "short" else (s, s)
        x = F.interpolate(x, size=(nh, nw), mode=self.cfg["interp"], antialias=True, align_corners=False)
        c = self.cfg["crop"]
        if c:
            t, l = (nh - c) // 2, (nw - c) // 2
            x = x[..., t:t + c, l:l + c]
        return ((x.clamp(0, 255) / 255.0 - self.mean) / self.std).to(self.dtype)

    def side(self):
        return self.cfg["crop"] or self.cfg["resize"][1]

    def _run(self, x):
        """forward pass in each model's own calling convention; the hooks fill self._out"""
        self._out = {}
        n = self.name
        if n in ("vjepa2", "vjepa21"):
            self.model(pixel_values_videos=x, skip_predictor=True)
        elif n == "videomae2":
            self.model.forward_features(x)
        elif n in ("qwen3vl", "internvideo3"):
            self.model(*qwen_patchify(x, self.cfg["patch"]))
        elif n == "videoprism":
            self._videoprism(x)
        elif self.cfg["repo"].startswith("torchvision:"):
            self.model(x)
        else:
            self.model(pixel_values=x)
        return self._out

    def _videoprism(self, x):
        """VideoPrism: spatial encoder on the frame, then the temporal encoder on the frame repeated 8 times"""
        m, B, T = self.model, len(x), self.cfg["single_t"]
        v = x[:, None].expand(-1, T, -1, -1, -1)
        h = m.spatial_embeddings(x[:, None], False)
        for layer in m.spatial_layers:
            h = layer(h)
        h = h[0] if isinstance(h, (tuple, list)) else h
        f = m.layernorm1(h)
        f = f[:, None].expand(-1, T, -1, -1).reshape(B * T, f.shape[1], f.shape[2])
        t = m.temporal_embeddings(f, v.shape, False)
        for layer in m.temporal_layers:
            t = layer(t)
            t = t[0] if isinstance(t, (tuple, list)) else t
        return t

    def _pool(self, tok, n_patch, B=None):
        """spatial mean: CNN maps over (H, W); token models over the last n_patch tokens (skips CLS/register tokens)"""
        if tok.ndim == 4:
            return tok.float().mean((2, 3))
        if self.name in ("qwen3vl", "internvideo3", "videoprism"):
            return tok.reshape(B, -1, tok.shape[-1]).float().mean(1)
        return tok[:, tok.shape[1] - n_patch:].float().mean(1)

    @torch.no_grad()
    def __call__(self, x):
        p = self.prep(x)
        if self.cfg["kind"] in ("cnn", "special"):
            out = self._run(p)
            return {l: self._pool(out[l], None, len(p)) for l in self.layers}
        g = self.side() // self.cfg["patch"]
        if self.cfg["kind"] == "image":
            out = self._run(p)
            return {l: self._pool(out[l], g * g) for l in self.layers}
        # video models: repeat the frame over time (V-JEPA 2 takes (B, T, C, H, W), VideoMAEv2 (B, C, T, H, W))
        t = self.cfg["single_t"]
        v = p[:, None].expand(-1, t, -1, -1, -1).contiguous() if self.name == "vjepa2" else p[:, :, None].expand(-1, -1, t, -1, -1).contiguous()
        out = self._run(v)
        return {l: self._pool(out[l], g * g * (t // self.cfg["tubelet"])) for l in self.layers}
