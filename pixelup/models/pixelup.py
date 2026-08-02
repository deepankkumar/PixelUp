"""PixelUp: zero-shot, VFM-agnostic semantic feature upsampling.

One trained checkpoint upsamples the patch-token features of any frozen target VFM.
Agnosticism is structural rather than learned: Q_HR and K_LR are built entirely from
the image (Pixel Encoder + frozen Semantic Encoder, both at width ``d_enc``), and the
target VFM's features enter only as values V_LR, consumed raw in channel chunks.
:class:`NeighborhoodCrossAttention` therefore holds no value-side parameters at all,
so the same weights serve any channel width (384 ... 4096).

Forward path::

    image ──► Semantic Encoder (frozen) ─────────────► S_3, S_2, S_1, S_0
    image ──► Pixel Encoder ─► theta_0 @ H/8
              theta_0, S_N ─► Cross-Attention Chain ─► theta_4 @ H×W
                            ─► smooth 1×1 ─► RoPE ──► Q_HR
                                             pool ──► K_LR
    Q_HR, K_LR, V_LR ─► neighborhood cross-attention ─► V_HR

Conventions:
    * The caller passes an ImageNet-normalized image; PixelUp de-normalizes back to
      [0, 1] internally (exact inverse, same statistics) before its own encoders.
    * The chain runs at ``semantic_scale``× the output grid so the query lands
      natively at (H_out, W_out).
    * Output channels equal the target VFM's width, matching the probe head.
    * Paper stage indices are used throughout: S_3 ... S_0 run H/2 ... H/16, so the
      final chain stage adds S_3 directly with no attention term.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from natten.functional import na2d, na2d_av, na2d_qk

from ..paths import semantic_encoder_dir
from .base import Upsampler

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)

#: Directory holding the frozen Semantic Encoder (DINOv3 ConvNeXt-S) weights.
#: Falls back to the HuggingFace cache when the bundled copy is absent.
SEMANTIC_ENCODER_DIR_DEFAULT = str(semantic_encoder_dir())

#: Arch fields recorded by checkpoints trained before the paper naming was adopted.
#: Their weights are unaffected, but their embedded config uses the old spelling; a
#: checkpoint whose arch fails to translate would load at the *default* width while
#: carrying different weights, so the mapping is applied on every read.
_LEGACY_ARCH_FIELDS = {
    "num_heads_chain": "num_heads_encoder",
    "num_heads_down": "num_heads_decoder",
    "pixel_enc_scale": "pixel_encoder_stride",
    "drop_cross_stages": "skip_attention_stages",
    "fuse_mode": "fusion",
    "chain_scale": "semantic_scale",
    "guide_scale": "semantic_scale",
    "v_dim": "value_dim",
}

def read_embedded_arch(blob) -> dict:
    """Return the arch block embedded in a checkpoint, in current field names.

    Args:
        blob: Object returned by ``torch.load`` on a PixelUp checkpoint.

    Returns:
        The arch mapping with every legacy field name translated. Empty when the
        checkpoint carries no embedded config.
    """
    if not isinstance(blob, dict):
        return {}
    arch = dict(blob.get("arch") or {})
    if not arch:
        # Older checkpoints nest the arch block inside a named config section.
        for section in (blob.get("config") or {}).values():
            block = section.get("arch") if isinstance(section, dict) else None
            if block:
                arch = dict(block)
                break
    return {_LEGACY_ARCH_FIELDS.get(k, k): v for k, v in arch.items()}


# --------------------------------------------------------------------------- #
# Frozen Semantic Encoder (DINOv3 ConvNeXt-S) — S_3 .. S_0
# --------------------------------------------------------------------------- #
def _remap_convnext_hf_to_timm(hf_sd: dict) -> dict:
    out = {}
    renum = lambda k: re.sub(r"^stages\.(\d+)\.", r"stages_\1.", k)
    for k, v in hf_sd.items():
        if k.startswith("stages.0.downsample_layers."):
            out["stem_" + k[len("stages.0.downsample_layers.") :]] = v
        elif ".downsample_layers." in k:
            out[renum(k.replace(".downsample_layers.", ".downsample."))] = v
        elif ".layers." in k:
            out[
                renum(
                    k.replace(".layers.", ".blocks.")
                    .replace(".depthwise_conv.", ".conv_dw.")
                    .replace(".layer_norm.", ".norm.")
                    .replace(".pointwise_conv1.", ".mlp.fc1.")
                    .replace(".pointwise_conv2.", ".mlp.fc2.")
                )
            ] = v
        elif k.startswith("layer_norm."):
            continue
        else:
            out[renum(k)] = v
    return out


#: Semantic Encoders this release ships, mapped to their S_0..S_3 stage widths.
#: ConvNeXt-S and ConvNeXt-T are shape-identical, differing only in the depth of
#: stage 2, so the encoder identity can never be recovered from the weights and
#: must be read from the field the checkpoint records.
SEMANTIC_ENCODERS = {
    "convnext_small.dinov3_lvd1689m": (96, 192, 384, 768),
    "convnext_tiny.dinov3_lvd1689m": (96, 192, 384, 768),
}
DEFAULT_SEMANTIC_ENCODER = "convnext_small.dinov3_lvd1689m"


class SemanticEncoder(nn.Module):
    """Frozen multi-scale image encoder producing S_0../4 .. S_3../32."""

    OUT_CH = (96, 192, 384, 768)

    def __init__(
        self,
        arch: str = DEFAULT_SEMANTIC_ENCODER,
        state_dict: dict | None = None,
        hf_dir: str = SEMANTIC_ENCODER_DIR_DEFAULT,
    ):
        super().__init__()
        import timm

        self.arch = arch
        # The pretrained tag is kept: it can carry model_args that change the graph,
        # so dropping it would build a subtly different encoder.
        self.model = timm.create_model(
            arch, pretrained=False, features_only=True, out_indices=(0, 1, 2, 3)
        )
        self.model = self.model.to(memory_format=torch.channels_last)
        if state_dict is None:
            from safetensors.torch import load_file

            state_dict = _remap_convnext_hf_to_timm(load_file(str(Path(hf_dir) / "model.safetensors")))
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        missing = [k for k in missing if not k.startswith("head.")]
        if missing or unexpected:
            raise RuntimeError(
                f"Semantic Encoder {arch!r} weight mismatch: "
                f"missing={missing[:4]} unexpected={list(unexpected)[:4]}"
            )
        self.model.requires_grad_(False).eval()
        self.OUT_CH = tuple(self.model.feature_info.channels())

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, image):
        if not image.is_contiguous(memory_format=torch.channels_last):
            image = image.contiguous(memory_format=torch.channels_last)
        s0, s1, s2, s3 = self.model(image)
        return s0, s1, s2, s3


# --------------------------------------------------------------------------- #
# Pixel encoder — image → initial query map
# --------------------------------------------------------------------------- #
class _ResBlock1x1(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, dim), nn.SiLU(), nn.Conv2d(dim, dim, 1, bias=False),
            nn.GroupNorm(8, dim), nn.SiLU(), nn.Conv2d(dim, dim, 1, bias=False),
        )

    def forward(self, x):
        return x + self.net(x)


class PixelEncoder(nn.Module):
    def __init__(self, d: int = 384):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.r1, self.r2 = _ResBlock1x1(64), _ResBlock1x1(64)
        self.expand = nn.Conv2d(64, d, 1, bias=False)
        self.r3, self.r4 = _ResBlock1x1(d), _ResBlock1x1(d)

    def forward(self, x):
        x = self.stem(x)
        x = self.r2(self.r1(x))
        x = self.expand(x)
        return self.r4(self.r3(x))


# --------------------------------------------------------------------------- #
# Spiral 2D RoPE
# --------------------------------------------------------------------------- #
def _rotate_half(x):
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    return rearrange(torch.stack((-x2, x1), dim=-1), "... d r -> ... (d r)")


def _rotate_freqs(freqs, angle_deg):
    n, _, d1, d2 = freqs.shape
    angle = math.radians(angle_deg)
    flat = freqs.reshape(n, n, -1).permute(2, 0, 1).unsqueeze(0).float()
    theta = torch.tensor(
        [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0]],
        dtype=torch.float32, device=freqs.device,
    ).unsqueeze(0)
    grid = F.affine_grid(theta, flat.size(), align_corners=True)
    rot = F.grid_sample(flat, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    rot = rot.squeeze(0).permute(1, 2, 0)
    return rot.reshape(n, n, d1, d2)


class SpiralRoPE2D(nn.Module):
    def __init__(self, dim: int, num_directions: int = 16, theta: float = 10000.0, pt_seq_len: int = 14):
        super().__init__()
        self.dim, self.num_directions, self.pt_seq_len = dim, num_directions, pt_seq_len
        K = num_directions
        eff = dim // K
        min_f = 1.0 / (theta ** ((eff - 2) / eff))
        half = eff // 2
        freqs = min_f * (theta ** (torch.arange(half - 1, -1, -1).float() / max(half - 1, 1)))
        self.register_buffer("freqs", freqs)
        self._cache: OrderedDict = OrderedDict()
        self._cache_max = 8

    def _build_freqs_2d(self, H, W, device, dtype):
        K, n = self.num_directions, max(H, W)
        t = torch.arange(n, device=device, dtype=dtype) / n * self.pt_seq_len
        freqs = torch.einsum("i, f -> i f", t, self.freqs.to(dtype))
        freqs = repeat(freqs, "n f -> n (f r)", r=2)
        g = freqs.reshape(n, freqs.shape[1] // 4, 4).repeat_interleave(K, dim=1)
        freqs = g.reshape(n, -1)
        f2d = torch.cat(
            [freqs[:, None, :].expand(n, n, -1), freqs[None, :, :].expand(n, n, -1)], dim=-1
        )
        grp = K * 4
        f2d = f2d.view(n, n, f2d.shape[-1] // grp, grp)
        for i in range(1, K):
            f2d[..., i * 4 : (i + 1) * 4] = _rotate_freqs(f2d[..., i * 4 : (i + 1) * 4], i * 90.0 / K)
        return f2d.view(n, n, -1)[:H, :W, : self.dim]

    def forward(self, x):
        B, C, H, W = x.shape
        key = (H, W, x.dtype, x.device.index if x.device.type == "cuda" else -1)
        entry = self._cache.get(key)
        if entry is None:
            f = self._build_freqs_2d(H, W, x.device, x.dtype)
            entry = (f.cos().contiguous(), f.sin().contiguous())
            self._cache[key] = entry
            while len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key, last=True)
        cos_f, sin_f = entry
        x_hwc = x.permute(0, 2, 3, 1)
        return (x_hwc * cos_f + _rotate_half(x_hwc) * sin_f).permute(0, 3, 1, 2)


# --------------------------------------------------------------------------- #
# Chain blocks
# --------------------------------------------------------------------------- #
class NNConvUpsample(nn.Module):
    """Nearest 2× + Conv3×3 (the production upsampling operator)."""

    def __init__(self, c_in: int, d_out: int, scale: int = 2):
        super().__init__()
        self.scale = scale
        self.conv = nn.Conv2d(c_in, d_out, 3, padding=1, bias=False)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=self.scale, mode="nearest"))


class PixelShuffleUpsample(nn.Sequential):
    """Conv -> PixelShuffle(scale). nn.Sequential so keys are `<stage>.0.weight`."""

    def __init__(self, c_in: int, d_out: int, scale: int = 2):
        super().__init__(nn.Conv2d(c_in, d_out * scale * scale, 3, padding=1, bias=False), nn.PixelShuffle(scale))


class CARAFEUpsample(nn.Module):
    """Content-Aware ReAssembly of FEatures (Wang et al. ICCV'19), pure-torch."""

    def __init__(self, c_in: int, d_out: int, scale: int = 2, cm: int = 64, k_encoder: int = 3, k_up: int = 5):
        super().__init__()
        self.scale, self.k_up = scale, k_up
        self.compress = nn.Conv2d(c_in, cm, 1, bias=False)
        self.content_encoder = nn.Conv2d(
            cm, (scale * scale) * (k_up * k_up), k_encoder, padding=k_encoder // 2, bias=False
        )
        self.proj = nn.Conv2d(c_in, d_out, 1, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        s, k = self.scale, self.k_up
        w = self.content_encoder(self.compress(x)).view(B, s * s, k * k, H, W).softmax(dim=2)
        x_pad = F.unfold(x, kernel_size=k, padding=k // 2).view(B, C, k * k, H, W)
        out = torch.einsum("bskhw, bckhw -> bcshw", w, x_pad)
        out = out.view(B, C, s, s, H, W).permute(0, 1, 4, 2, 5, 3).contiguous().view(B, C, H * s, W * s)
        return self.proj(out)


def build_up_module(method: str, c_in: int, d_out: int, scale: int = 2):
    """Factory for the chain's `up_sX` slot. method in {nnconv, pixshuffle, carafe}."""
    m = method.lower()
    if m == "nnconv":
        return NNConvUpsample(c_in, d_out, scale)
    if m == "pixshuffle":
        return PixelShuffleUpsample(c_in, d_out, scale)
    if m == "carafe":
        return CARAFEUpsample(c_in, d_out, scale)
    raise ValueError(f"unknown up_method={method!r}")


class _RMSNorm(nn.RMSNorm):
    def forward(self, x):
        return super().forward(x.to(self.weight.dtype)).to(x.dtype)


class CrossAttentionStage(nn.Module):
    """Windowed neighborhood cross-attention: Q at HR grid, KV at the ConvNeXt stage grid."""

    def __init__(self, d: int = 384, c_kv: int = 384, num_heads: int = 6, kernel_size: int = 9, mlp_ratio: int = 4):
        super().__init__()
        assert d % num_heads == 0
        self.num_heads, self.head_dim = num_heads, d // num_heads
        self.scale = self.head_dim ** -0.5
        self.kernel_size = kernel_size
        self.norm_q, self.norm_kv = _RMSNorm(d), _RMSNorm(c_kv)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(c_kv, d, bias=False)
        self.v_proj = nn.Linear(c_kv, d, bias=False)
        self.norm_ffn = _RMSNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * mlp_ratio, bias=False), nn.GELU(), nn.Linear(d * mlp_ratio, d, bias=False)
        )

    def forward(self, q_2d, kv_2d, global_attn: bool = False):
        B, _, Hq, Wq = q_2d.shape
        _, _, Hk, Wk = kv_2d.shape
        h, dh = self.num_heads, self.head_dim
        q_tok = rearrange(q_2d, "b c h w -> b (h w) c")
        kv_tok = rearrange(kv_2d, "b c h w -> b (h w) c")
        q = self.q_proj(self.norm_q(q_tok))
        kv_n = self.norm_kv(kv_tok)
        k, v = self.k_proj(kv_n), self.v_proj(kv_n)
        if global_attn:
            # DEIMv2 chain: Q at (Ho,Wo), KV at its scale-native res. Dense attention,
            # no neighborhood window and no dilation (nothing to align spatially).
            qh = rearrange(q, "b n (h e) -> b h n e", h=h)
            kh = rearrange(k, "b n (h e) -> b h n e", h=h)
            vh = rearrange(v, "b n (h e) -> b h n e", h=h)
            out = F.scaled_dot_product_attention(qh, kh, vh, scale=self.scale)
            out = rearrange(out, "b h n e -> b n (h e)")
            x = q_tok + out
            x = x + self.ffn(self.norm_ffn(x))
            return rearrange(x, "b (h w) c -> b c h w", h=Hq, w=Wq).contiguous()
        dilation = (max(1, Hq // Hk), max(1, Wq // Wk))
        k_up = F.interpolate(
            k.permute(0, 2, 1).reshape(B, h * dh, Hk, Wk), size=(Hq, Wq), mode="nearest-exact"
        ).to(q.dtype)
        v_up = F.interpolate(
            v.permute(0, 2, 1).reshape(B, h * dh, Hk, Wk), size=(Hq, Wq), mode="nearest-exact"
        ).to(q.dtype)
        q4 = rearrange(q.permute(0, 2, 1).reshape(B, h * dh, Hq, Wq), "b (n e) h w -> b h w n e", n=h)
        k4 = rearrange(k_up, "b (n e) h w -> b h w n e", n=h)
        v4 = rearrange(v_up, "b (n e) h w -> b h w n e", n=h)
        out = na2d(q4, k4, v4, kernel_size=self.kernel_size, dilation=dilation, scale=self.scale)
        out = out.reshape(B, Hq * Wq, h * dh)
        x = q_tok + out
        x = x + self.ffn(self.norm_ffn(x))
        return rearrange(x, "b (h w) c -> b c h w", h=Hq, w=Wq).contiguous()


class NeighborhoodCrossAttention(nn.Module):
    """Final neighborhood cross-attention from the HR query grid to the (refined) VFM features."""

    def __init__(self, d_enc: int, value_dim: int, num_heads: int = 6, kernel_size: int = 9, value_chunk: int = 64):
        super().__init__()
        assert d_enc % num_heads == 0
        self.num_heads, self.head_dim = num_heads, d_enc // num_heads
        self.scale = self.head_dim ** -0.5
        self.kernel_size, self.value_chunk = kernel_size, value_chunk
        self.q_proj = nn.Linear(d_enc, d_enc, bias=False)
        self.k_proj = nn.Linear(d_enc, d_enc, bias=False)
        self.norm_q, self.norm_k = _RMSNorm(d_enc), _RMSNorm(d_enc)
        self._grid: Optional[Tuple[int, int, int, int]] = None
        # Window control (no retraining; weights are dilation-agnostic).
        # dilation = Ho/Hk by default, so the K x K window spans kernel*dilation
        # pixels. At large upsampling ratios that window covers a huge fraction of
        # the image and over-smooths. `max_dilation` caps it.
        self.max_dilation: Optional[int] = None

    def forward(self, q, k, v):
        B, Nq, _ = q.shape
        Nk = k.shape[1]
        h, dh = self.num_heads, self.head_dim
        vd = v.shape[-1]
        Ho, Wo, Hk, Wk = self._grid
        dy, dx = max(1, Ho // Hk), max(1, Wo // Wk)
        if self.max_dilation is not None:
            dy, dx = min(dy, self.max_dilation), min(dx, self.max_dilation)
        dilation = (dy, dx)
        q_p = self.q_proj(self.norm_q(q)).to(torch.bfloat16)
        k_p = self.k_proj(self.norm_k(k)).to(torch.bfloat16)
        v_p = v.to(torch.bfloat16)
        qh = rearrange(q_p.permute(0, 2, 1).reshape(B, h * dh, Ho, Wo), "b (n e) h w -> b n h w e", n=h)
        k_2d = k_p.permute(0, 2, 1).reshape(B, h * dh, Hk, Wk)
        k_up = F.interpolate(k_2d, size=(Ho, Wo), mode="nearest-exact").to(q_p.dtype)
        kh = rearrange(k_up, "b (n e) h w -> b n h w e", n=h)
        scores = na2d_qk(qh, kh, kernel_size=self.kernel_size, dilation=dilation) * self.scale
        weights = scores.softmax(dim=-1).mean(dim=1, keepdim=True).contiguous()
        v_lr_chw = v_p.permute(0, 2, 1).reshape(B, vd, Hk, Wk)
        outs = []
        for c0 in range(0, vd, self.value_chunk):
            v_hr_c = F.interpolate(
                v_lr_chw[:, c0 : c0 + self.value_chunk], size=(Ho, Wo), mode="nearest-exact"
            ).to(q_p.dtype)
            v_h1 = rearrange(v_hr_c, "b (n e) h w -> b n h w e", n=1).contiguous()
            outs.append(na2d_av(weights, v_h1, kernel_size=self.kernel_size, dilation=dilation).squeeze(1))
        return torch.cat(outs, dim=-1).reshape(B, Nq, vd)


# --------------------------------------------------------------------------- #
# PixelUp (NAF Upsampler interface)
# --------------------------------------------------------------------------- #
class PixelUp(Upsampler):
    """Semantic-Aware Upsampler. VFM-agnostic: holds no `value_dim` parameters.

    `value_dim` is accepted only to size the channel-chunk loop; it is NOT a weight
    shape, so the same checkpoint upsamples any VFM's features.
    """

    # Arch knobs read from each checkpoint's embedded config, so every ablation
    # variant (d_enc / heads / fusion / up-operator) loads without hand-editing.
    _ARCH_KEYS = (
        "d_enc", "num_heads_encoder", "num_heads_decoder", "rope_directions",
        "chain_q_rope", "use_smooth", "fusion", "skip_attention_stages",
        "up_method", "up_scale", "pixel_encoder_stride", "q_norm_stages",
        # DEIMv2 chain. NOT detectable from the weights (it changes only the forward
        # path, not any tensor shape), so it MUST be passed explicitly for any ckpt
        # trained with it -- otherwise the ckpt loads clean and runs the wrong chain.
        "stage_pool_factors",
        # Same trap: dense-global vs windowed-NATTEN chain attention is weight-identical.
        "chain_global_attn",
    )

    def __init__(
        self,
        checkpoint: str | None = None,
        value_dim: int = 1024,
        kernel_size: int = 9,
        semantic_scale: float = 2.0,
        semantic_encoder: str | dict | None = None,
        semantic_encoder_dir: str = SEMANTIC_ENCODER_DIR_DEFAULT,
        name: str = "pixelup",
        **overrides,
    ):
        super().__init__()
        if checkpoint is None:
            sd, cfg_arch = None, {}
        else:
            blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if isinstance(blob, dict):
                sd = blob.get("state_dict") or blob.get("model") or blob
            else:
                sd = blob
            cfg_arch = read_embedded_arch(blob)

        # Resolve arch. Order: production defaults -> ckpt config (non-None only;
        # older ckpts store None) -> structure DETECTED from the weights (the only
        # fully reliable source) -> explicit kwargs.
        a = dict(
            d_enc=384, num_heads_encoder=6, num_heads_decoder=6, rope_directions=16,
            chain_q_rope=False, use_smooth=True, fusion="cross_only",
            skip_attention_stages="s0", up_method="nnconv", up_scale=2, pixel_encoder_stride=16,
            q_norm_stages=False, stage_pool_factors="", chain_global_attn=False,
        )
        a.update({k: cfg_arch[k] for k in self._ARCH_KEYS if cfg_arch.get(k) is not None})
        if sd is not None:
            a.update(self._detect_arch(sd))
        a.update({k: v for k, v in overrides.items() if k in self._ARCH_KEYS})

        self.value_dim = value_dim
        self.name = name
        self.semantic_scale = semantic_scale
        self.pixel_encoder_stride = int(a["pixel_encoder_stride"])
        self.fusion = str(a["fusion"])
        self.chain_q_rope = bool(a["chain_q_rope"])
        spf = str(a["stage_pool_factors"] or "")
        self.stage_pool_factors = [int(x) for x in spf.split(",")] if spf else None
        if self.stage_pool_factors is not None and len(self.stage_pool_factors) != 4:
            raise ValueError("stage_pool_factors must have 4 entries, e.g. '8,4,2,1'")
        self.chain_global_attn = bool(a["chain_global_attn"])
        self.arch = a

        d_enc = int(a["d_enc"])
        hc, hd = int(a["num_heads_encoder"]), int(a["num_heads_decoder"])
        up_method, up_scale = str(a["up_method"]), int(a["up_scale"])
        dropped = {s.strip() for s in str(a["skip_attention_stages"]).split(",") if s.strip()}

        self.semantic_encoder = self._build_semantic_encoder(
            sd, cfg_arch, semantic_encoder, semantic_encoder_dir
        )
        c0, c1, c2, c3 = self.semantic_encoder.OUT_CH
        self.pixel_enc = PixelEncoder(d_enc)

        def _stage(c_x, tag):
            up = build_up_module(up_method, c_x, d_enc, up_scale)
            # fusion: "cross_only" -> additive skip; "fuse_only"/"both" -> concat+1x1
            fuse = nn.Conv2d(2 * d_enc, d_enc, 1, bias=False) if self.fusion in ("both", "fuse_only") else None
            use_cross = self.fusion in ("both", "cross_only") and tag not in dropped
            cross = CrossAttentionStage(d_enc, c_x, hc, kernel_size) if use_cross else None
            return up, fuse, cross

        self.up_s3, self.fuse_s3, self.cross_s3 = _stage(c3, "s3")
        self.up_s2, self.fuse_s2, self.cross_s2 = _stage(c2, "s2")
        self.up_s1, self.fuse_s1, self.cross_s1 = _stage(c1, "s1")
        self.up_s0, self.fuse_s0, self.cross_s0 = _stage(c0, "s0")

        self.q_rope = SpiralRoPE2D(d_enc, int(a["rope_directions"])) if self.chain_q_rope else None
        self.q_norm = _RMSNorm(d_enc) if bool(a["q_norm_stages"]) else None

        if bool(a["use_smooth"]):
            self.smooth = nn.Conv2d(d_enc, d_enc, 1, bias=False)
            with torch.no_grad():
                self.smooth.weight.zero_()
                for c in range(d_enc):
                    self.smooth.weight[c, c, 0, 0] = 1.0
        else:
            self.smooth = nn.Identity()
        self.rope = SpiralRoPE2D(d_enc, int(a["rope_directions"]))
        self.attention = NeighborhoodCrossAttention(d_enc, value_dim, hd, kernel_size)

        self.register_buffer("_mean", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(IMNET_STD).view(1, 3, 1, 1), persistent=False)

        if sd is not None:
            self._load_weights(sd, checkpoint)

    # -- semantic encoder --------------------------------------------------- #
    @staticmethod
    def _encoder_state_dict(sd) -> dict:
        """Pull the frozen encoder's tensors out of a checkpoint's state dict."""
        if sd is None:
            return {}
        for prefix in ("semantic_encoder.model.", "convnext.model."):
            found = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
            if found:
                return found
        return {}

    @classmethod
    def _build_semantic_encoder(cls, sd, cfg_arch, spec, encoder_dir) -> SemanticEncoder:
        """Construct the frozen encoder, preferring the checkpoint's own weights.

        The identity is taken from an explicit spec, else from the checkpoint's
        recorded field, else the default. It is never inferred from tensor shapes:
        the shipped encoders differ only in stage depth, and a pretrained tag
        changes no shape at all, so shape matching cannot separate them.
        """
        arch, source = None, "checkpoint"
        if isinstance(spec, str):
            arch, source = spec, "explicit"
        elif spec is not None:
            arch = spec.get("arch")
            source = spec.get("source") or "checkpoint"

        if arch is None:
            recorded = cfg_arch.get("semantic_encoder")
            if isinstance(recorded, dict):
                arch = recorded.get("arch")
            arch = arch or cfg_arch.get("semantic_encoder_arch") or DEFAULT_SEMANTIC_ENCODER

        encoder_sd = cls._encoder_state_dict(sd) if source != "bundled" else {}
        if encoder_sd:
            return SemanticEncoder(arch, state_dict=encoder_sd)
        if arch != DEFAULT_SEMANTIC_ENCODER:
            raise RuntimeError(
                f"Semantic Encoder {arch!r} has no weights: the checkpoint carries none and only "
                f"{DEFAULT_SEMANTIC_ENCODER!r} is bundled under {encoder_dir}"
            )
        return SemanticEncoder(arch, hf_dir=encoder_dir)

    # -- arch detection ----------------------------------------------------- #
    @staticmethod
    def _detect_arch(sd) -> dict:
        """Infer structural knobs from the checkpoint's keys/shapes.

        The embedded config is unreliable (older runs store `None` for knobs that
        were left at their code default), so the weights are the source of truth
        for anything that changes the module graph.
        """
        k = set(sd)
        det = {}
        # d_enc from the pixel encoder's expand conv: [d_enc, 64, 1, 1]
        if "pixel_enc.expand.weight" in sd:
            det["d_enc"] = int(sd["pixel_enc.expand.weight"].shape[0])
        # multiscale fusion: concat+1x1 present? cross-attn present?
        has_fuse = any(x.startswith("fuse_s") for x in k)
        has_cross = any(x.startswith("cross_s") for x in k)
        det["fusion"] = "both" if (has_fuse and has_cross) else ("fuse_only" if has_fuse else "cross_only")
        # which chain stages dropped their cross-attn
        det["skip_attention_stages"] = ",".join(
            s for s in ("s0", "s1", "s2", "s3") if has_cross and not any(x.startswith(f"cross_{s}.") for x in k)
        )
        # up-operator, from the up_s3 slot's key signature
        if any(x.startswith("up_s3.conv.") for x in k):
            det["up_method"] = "nnconv"
        elif any(x.startswith("up_s3.compress.") for x in k):
            det["up_method"] = "carafe"
        elif "up_s3.0.weight" in k:
            det["up_method"] = "pixshuffle"
        det["chain_q_rope"] = any(x.startswith("q_rope.") for x in k)
        det["use_smooth"] = "smooth.weight" in k
        det["q_norm_stages"] = "q_norm.weight" in k
        return det

    # -- weights ----------------------------------------------------------- #
    def _load_weights(self, sd, path):
        # The frozen encoder is already built and loaded; everything else in the
        # file belongs to the trained upsampler.
        skip = ("semantic_encoder.", "convnext.", "refiner.", "ce.", "proj_s")
        up_sd = {k: v for k, v in sd.items() if not k.startswith(skip)}
        model_sd = self.state_dict()
        bad = [
            f"{k}: ckpt{tuple(v.shape)} != model{tuple(model_sd[k].shape)}"
            for k, v in up_sd.items()
            if k in model_sd and tuple(model_sd[k].shape) != tuple(v.shape)
        ]
        unexpected = [k for k in up_sd if k not in model_sd]
        missing = [k for k in model_sd if k not in up_sd and not k.startswith("semantic_encoder.")]
        if bad or unexpected or missing:
            raise RuntimeError(
                f"PixelUp arch/ckpt mismatch for {path}\n  shape: {bad[:4]}\n  "
                f"unexpected: {unexpected[:4]}\n  missing: {missing[:4]}"
            )
        self.load_state_dict(up_sd, strict=False)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        # The Semantic Encoder is frozen in every protocol; keep it in eval.
        super().train(mode)
        self.semantic_encoder.eval()
        return self

    # -- chain -------------------------------------------------------------- #
    def _chain(self, image01, sf, q_size=None):
        x_norm = (image01 - self._mean) / self._std
        s0, s1, s2, s3 = sf
        H, W = x_norm.shape[-2:]
        ps = self.pixel_encoder_stride
        x_q0 = F.interpolate(
            x_norm, size=(max(1, H // ps), max(1, W // ps)), mode="bilinear", align_corners=False
        )
        q = self.pixel_enc(x_q0)

        # DEIMv2 chain (stage_pool_factors set): Q is pooled straight to the chain
        # target and STAYS there. Per stage, KV is left at its scale-native res and
        # attention goes global -- no inter-stage interp, no neighborhood window.
        deimv2 = self.stage_pool_factors is not None
        if deimv2:
            Ho, Wo = q_size if q_size is not None else (max(1, H // 16), max(1, W // 16))
            if q.shape[-2:] != (Ho, Wo):
                q = F.adaptive_avg_pool2d(q, (Ho, Wo))

        if self.q_rope is not None:
            q = self.q_rope(q)

        if deimv2:
            def dstage(q, up, fuse, cross, s):
                s_up = up(s)
                if s_up.shape[-2:] != (Ho, Wo):
                    s_up = F.adaptive_avg_pool2d(s_up, (Ho, Wo))
                q = fuse(torch.cat([q, s_up], dim=1)) if fuse is not None else q + s_up
                if cross is not None:
                    q = q + cross(q, s, global_attn=True)
                if self.q_norm is not None:
                    q = self.q_norm(q.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()
                return q

            q = dstage(q, self.up_s3, self.fuse_s3, self.cross_s3, s3)
            q = dstage(q, self.up_s2, self.fuse_s2, self.cross_s2, s2)
            q = dstage(q, self.up_s1, self.fuse_s1, self.cross_s1, s1)
            q = dstage(q, self.up_s0, self.fuse_s0, self.cross_s0, s0)
            return q

        def stage(q, up, fuse, cross, s, interp):
            if interp and not getattr(self, "fixed_q", False):
                q = F.interpolate(q, scale_factor=2.0, mode="bilinear", align_corners=False)
                if self.q_rope is not None:
                    q = self.q_rope(q)
            s_up = up(s)
            if s_up.shape[-2:] != q.shape[-2:]:
                s_up = F.interpolate(s_up, size=q.shape[-2:], mode="bilinear", align_corners=False)
            # multiscale fusion: concat+1x1 ("fuse_only"/"both") vs additive skip ("cross_only")
            q = fuse(torch.cat([q, s_up], dim=1)) if fuse is not None else q + s_up
            if cross is not None:
                # windowed (NATTEN) cross-attn residual; dense global if the ckpt was trained so
                q = q + cross(q, s, global_attn=self.chain_global_attn)
            if self.q_norm is not None:       # optional inter-stage RMSNorm
                q = self.q_norm(q.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()
            return q

        q = stage(q, self.up_s3, self.fuse_s3, self.cross_s3, s3, interp=False)
        q = stage(q, self.up_s2, self.fuse_s2, self.cross_s2, s2, interp=True)
        q = stage(q, self.up_s1, self.fuse_s1, self.cross_s1, s1, interp=True)
        q = stage(q, self.up_s0, self.fuse_s0, self.cross_s0, s0, interp=True)
        return q

    # -- NAF interface ------------------------------------------------------ #
    def forward(self, image, features, output_size, *args, **kwargs):
        """image: ImageNet-normalized [B,3,H,W]. features: VFM [B,value_dim,h,w].
        output_size: (Ho,Wo). Returns [B, value_dim, Ho, Wo].

        Small-output handling: NATTEN needs every ConvNeXt stage >= kernel*dilation,
        i.e. guide short side >= 576px, i.e. output short side >= 288 at the TRAINED
        semantic_scale=2. For smaller targets we do NOT inflate semantic_scale (that changes
        the trained guide:output ratio); instead we upsample at an integer multiple k
        of the target in the trained geometry and average-pool the OUTPUT features
        k x k back to the requested size."""
        Ho, Wo = int(output_size[0]), int(output_size[1])
        min_out = math.ceil(576.0 / max(self.semantic_scale, 1e-6))
        if min(Ho, Wo) < min_out:
            k = math.ceil(min_out / min(Ho, Wo))
            big = self.forward(image, features, (Ho * k, Wo * k), *args, **kwargs)
            return F.adaptive_avg_pool2d(big, (Ho, Wo))

        # NAF normalizes with ImageNet stats; PixelUp re-normalizes internally -> invert.
        img01 = (image * self._std + self._mean).clamp(0, 1)

        # Run the chain at semantic_scale × output res so the query grid lands at (Ho,Wo).
        ch = max(32, int(round(Ho * self.semantic_scale / 32)) * 32)
        cw = max(32, int(round(Wo * self.semantic_scale / 32)) * 32)
        img_chain = F.interpolate(img01, size=(ch, cw), mode="bilinear", align_corners=False)

        x_norm = (img_chain - self._mean) / self._std
        sf = self.semantic_encoder(x_norm)               # S_0..S_3 image guidance

        # Production Upsampler.forward ALWAYS passes output_size into _chain, so the
        # DEIMv2 branch pins Q at the true output grid. Omitting it silently fell back
        # to chain_H//16 (56 at the probe geometry) and bilinearly smeared Q 8x.
        q = self._chain(img_chain, sf, q_size=(Ho, Wo))  # cross-attention chain
        enc = self.rope(self.smooth(q))                  # smooth 1x1 + spiral RoPE

        Hk, Wk = features.shape[-2:]
        k_2d = enc if enc.shape[-2:] == (Hk, Wk) else F.adaptive_avg_pool2d(enc, (Hk, Wk))
        if enc.shape[-2:] == (Ho, Wo):
            q_2d = enc
        elif enc.shape[-2] >= Ho and enc.shape[-1] >= Wo:
            q_2d = F.adaptive_avg_pool2d(enc, (Ho, Wo))
        else:
            q_2d = F.interpolate(enc, size=(Ho, Wo), mode="bilinear", align_corners=False)

        self.attention._grid = (Ho, Wo, Hk, Wk)
        hr_tok = self.attention(
            rearrange(q_2d, "b c h w -> b (h w) c"),
            rearrange(k_2d, "b c h w -> b (h w) c"),
            rearrange(features, "b c h w -> b (h w) c"),
        )
        return rearrange(hr_tok, "b (h w) c -> b c h w", h=Ho, w=Wo).float()
