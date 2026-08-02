# PixelUp

**Zero-shot semantic feature upsampling.**

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)

## Updates

- [x] **2026-08-02** — Code and the two pretrained checkpoints released (ConvNeXt-S and ConvNeXt-T variants) with a visualisation notebook.
- [ ] **arXiv preprint** — link to follow.
- [ ] **Evaluation code** — linear-probe segmentation and depth, boundary-aware metrics.
- [ ] **Training code** — the distillation trainer.

Vision foundation models emit features on a coarse patch grid — a 448×448 image becomes a
28×28 map. Dense tasks need those features back at pixel resolution. PixelUp does that
lift, and it does it **once**: a single 6.27M-parameter upsampler serves the features of
*any* target VFM, at any channel width, with no per-VFM training and no fine-tuning.

That is structural, not incidental. The query and the key are built entirely from the
image — a shallow **Pixel Encoder** and a frozen **Semantic Encoder** fused by a
coarse-to-fine **Cross-Attention Chain**. The target VFM's features enter only as values,
consumed raw in channel chunks. The decoder holds **zero parameters tied to the VFM's
channel width**, which is why one checkpoint generalises from a 384-channel ViT-S to a
4096-channel ViT-7B without seeing either during training.

```
image ──► Pixel Encoder ───────────────► theta_0
                                            │
image ──► Semantic Encoder (frozen) ──► S_0 … S_3
                                            │
                       Cross-Attention Chain (coarse → fine)
                                            ▼
                       smoothing 1×1 ──► RoPE ──► Q_HR ──► K_LR (pooled)
                                                     │        │
target VFM ─────────────────────────────► V_LR ──────┴────────┴──► V_HR
```

This is a preview release: the model, the two checkpoints, and a notebook to look at what
they do. Evaluation harnesses and training code are not included.

---

## Install

The repository is private, so `git` and `pip` both need credentials. Either add your SSH
key to your GitHub account and use the SSH URL, or use a personal access token with `repo`
scope over HTTPS.

```bash
git clone git@github.com:deepankkumar/PixelUp.git      # SSH
cd PixelUp

python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebook]"
```

Installing straight from the remote works too, once your credentials are in place:

```bash
pip install "pixelup @ git+ssh://git@github.com/deepankkumar/PixelUp.git"
```

**NATTEN must be `>=0.17,<0.20`.** PixelUp's decoder averages the neighborhood softmax over
heads before applying it to the values, which needs the split `na2d_qk` / `na2d_av`
kernels. NATTEN 0.20 removed both in favour of a fused `na2d`, which cannot express a
head-averaged weight map. The bound is enforced in `pyproject.toml`; if you assemble an
environment by hand, do not let it drift.

Reference environment: Python 3.12, torch 2.10 + cu128, NATTEN 0.17.5, one 46 GB L40S.
A CUDA GPU is required — NATTEN has no CPU path.

### Checkpoints

The two `.pth` files are **not in git history** — at 213 MiB and 130 MiB they exceed
GitHub's 100 MiB blob limit. They are attached to the repository's latest Release, so a
clone stays about a megabyte. Fetch them with the GitHub CLI, which reuses the credentials
you already authenticated with:

```bash
gh auth login                                    # once
gh release download --repo deepankkumar/PixelUp --dir weights --pattern '*.pth'
```

Or download them from the Releases page in the browser and drop both files into
`weights/`. To keep them somewhere else, point `PIXELUP_WEIGHTS` at that directory.

Verify what you got:

```bash
python -c "import torch; b=torch.load('weights/pixelup_convnext_s.pth', weights_only=True); \
print(b['format'], b['arch']['semantic_encoder']['arch'], len(b['state_dict']), 'tensors')"
# pixelup-1 convnext_small.dinov3_lvd1689m 400 tensors
```

Backbone weights are downloaded on first use from the Hugging Face hub and `torch.hub`.
Point `HF_HOME` and `TORCH_HOME` at wherever you keep caches. The DINOv3 repositories are
gated: accept the terms on the Hub and `huggingface-cli login` first.

---

## Use

```python
import torch
from pixelup.models import build_upsampler
from pixelup.vfm import TargetVFM

device = "cuda"
backbone = TargetVFM("vit_base_patch16_dinov3.lvd1689m").to(device).eval()
model = build_upsampler(
    "pixelup",
    checkpoint="weights/pixelup_convnext_s.pth",
    value_dim=768,               # the backbone's channel width
).to(device).eval()

image_bb = ...                   # (1,3,448,448), backbone's own normalisation
image_up = ...                   # (1,3,448,448), ImageNet normalisation

with torch.no_grad():
    lr = backbone(image_bb)      # (1, 768, 28, 28)
    hr = model(image_up, lr, (448, 448))   # (1, 768, 448, 448)
```

Two normalisations of the same image are in play and they are not interchangeable: the
backbone gets its own statistics (`backbone.config["mean"] / ["std"]`), the upsampler gets
ImageNet. The RADIO family declares mean 0 / std 1 because its wrapper conditions raw
`[0,1]` pixels internally — handing it an ImageNet-normalised tensor degrades everything
silently rather than raising.

`value_dim` sizes the channel-chunk loop only. It is not a weight shape, which is why the
same checkpoint serves any width.

### Notebook

```bash
jupyter lab notebooks/visualize.ipynb
```

Pick an image, an output resolution, a backbone and a checkpoint from widgets; the
notebook renders a shared-basis PCA panel and a per-pixel cosine-similarity probe. It runs
top to bottom without touching a control.

---

## The two variants

They share the upsampler exactly and differ only in the frozen Semantic Encoder.

| Config | Checkpoint | Upsampler | Frozen encoder | File |
| --- | --- | ---: | ---: | ---: |
| default | `weights/pixelup_convnext_s.pth` | 6.27M | ConvNeXt-S, 49.45M | 213 MiB |
| smaller guide | `weights/pixelup_convnext_t.pth` | 6.27M | ConvNeXt-T, 27.82M | 130 MiB |

Report the parameter count as the 6.27M upsampler split from the frozen encoder. A bare
`requires_grad` sum is zero — every module is frozen at inference.

Checkpoints carry their own architecture, including the identity of the Semantic Encoder,
so nothing about the architecture is declared in a config and a checkpoint cannot load as
the wrong model. This matters more than it sounds: ConvNeXt-S and ConvNeXt-T share the
stage widths `(96, 192, 384, 768)` and differ only in the depth of stage 2, so the two
files fit each other's graph exactly and no shape check can separate them. The encoder is
therefore rebuilt from the tensors each checkpoint carries, under the name it records; a
disagreement between the two raises rather than substituting an encoder.

---

## Target VFMs

`configs/vfm/*.yaml` records each backbone's feature dimension and patch size as explicit
fields, never inferred from the model name.

| Config | Model | Feature dim | Patch |
| --- | --- | ---: | ---: |
| `dinov3_s` | DINOv3-S | 384 | 16 |
| `dinov3_b` | DINOv3-B | 768 | 16 |
| `dinov3_l` | DINOv3-L | 1024 | 16 |
| `dinov3_7b` | DINOv3-7B | 4096 | 16 |
| `dinov2_r` | DINOv2-R | 768 | 14 |
| `radiov2_5_b` | RADIOv2.5-B | 768 | 16 |
| `c_radiov3_b` | C-RADIOv3-B | 768 | 16 |
| `radiov4_so400m` | C-RADIOv4-SO400M | 1152 | 16 |
| `franca_b` | Franca-B | 768 | 14 |

Memory scales as `C × H_out × W_out`. DINOv3-B at 448 costs about 8 GB for a single
forward with PixelUp attached; DINOv3-7B needs a card to itself.

---

## Questions and feedback

Issues and Discussions are enabled on this repository — please use them rather than email,
so answers stay searchable for everyone with access. When reporting a problem, include
your torch and NATTEN versions, the GPU, and the checkpoint and backbone you used.

---

## 👍 Acknowledgements

Many thanks to these excellent open source projects:

**Feature upsampling — the work this builds on**

- [NAF](https://github.com/valeoai/NAF) (Apache-2.0) — the neighborhood-attention
  formulation this decoder follows, and the linear-probing protocol used to evaluate it.
  The target-VFM wrapper here is derived from NAF's model-loading code.
- [JAFAR](https://github.com/PaulCouairon/JAFAR) (Apache-2.0) — attention-based upsampling
  with an image-derived query, the design this work generalises to be VFM-agnostic. Parts
  of the backbone wrapper come from JAFAR.
- [AnyUp](https://github.com/wimmerth/anyup) (CC BY 4.0) — feature-agnostic upsampling, and
  the closest point of comparison for the zero-shot claim here.
- [FeatUp](https://github.com/mhamilton723/FeatUp) (MIT) — the task-agnostic framing that
  opened this line of work.
- [CARAFE](https://arxiv.org/abs/1905.02188) — content-aware reassembly, reimplemented in
  pure PyTorch here as one of the selectable stage-upsampling operators.

**Core dependencies**

- [NATTEN](https://github.com/SHI-Labs/NATTEN) (MIT) — the neighborhood-attention CUDA
  kernels the decoder is built on. PixelUp head-averages the neighborhood softmax before
  applying it to the values, which is only expressible with NATTEN's split `na2d_qk` /
  `na2d_av` entry points, hence the `>=0.17,<0.20` pin.
- [PyTorch](https://github.com/pytorch/pytorch) and
  [torchvision](https://github.com/pytorch/vision) (BSD-3-Clause).
- [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0) — every backbone
  and the ConvNeXt Semantic Encoder are built and loaded through it.
- [einops](https://github.com/arogozhnikov/einops) (MIT) — the rearrangements throughout the
  attention path.
- [safetensors](https://github.com/huggingface/safetensors) (Apache-2.0) — Semantic Encoder
  weight loading.
- [OmegaConf](https://github.com/omry/omegaconf) (BSD-3-Clause) — the backbone configs.
- [NumPy](https://github.com/numpy/numpy) (BSD-3-Clause),
  [Pillow](https://github.com/python-pillow/Pillow) (MIT-CMU),
  [Matplotlib](https://github.com/matplotlib/matplotlib) (PSF-based) and
  [ipywidgets](https://github.com/jupyter-widgets/ipywidgets) (BSD-3-Clause) — the
  visualisation notebook.

**Frozen backbones**

- [DINOv3](https://github.com/facebookresearch/dinov3) — the ConvNeXt-S / ConvNeXt-T
  Semantic Encoders and the ViT-S/B/L/7B target VFMs.
- [DINOv2](https://github.com/facebookresearch/dinov2) (Apache-2.0),
  [RADIO](https://github.com/NVlabs/RADIO) and
  [Franca](https://github.com/valeoai/Franca) — additional target VFMs.

Model weights carry their own terms, indexed in [`NOTICE.md`](NOTICE.md).

## Citation

```bibtex
@article{pixelup,
  title   = {PixelUp: Zero-Shot Semantic Feature Upsampling for Fine-Grained Vision Tasks},
  author  = {PixelUp authors},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

MIT — see [`LICENSE`](LICENSE). Third-party components and model weights carry their own
terms, indexed in [`NOTICE.md`](NOTICE.md).
