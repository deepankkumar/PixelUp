<div align="center">

# PixelUp

### Zero-Shot Semantic Feature Upsampling for Fine-Grained Vision Tasks

Deepank Singh · Anurag Nihal · Vedhus Hoskere

*University of Houston*

[![arXiv](https://img.shields.io/badge/arXiv-2608.02792-b31b1b.svg)](https://arxiv.org/abs/2608.02792)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb.svg)](https://pixelup-project.vercel.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)

<img src="assets/teaser.png" alt="PixelUp lifts any frozen VFM's patch features to pixel resolution" width="100%">

</div>

PixelUp is a zero-shot, VFM-agnostic feature upsampler. PixelUp lifts the coarse patch
tokens of any VFM to dense, pixel-level features via guidance from the multi-scale features
of a frozen Semantic Encoder (DINOv3 ConvNeXt-S). PixelUp outperforms prior VFM-agnostic
upsamplers and the VFM-specific JAFAR across diverse dense prediction tasks.

## Updates

- [x] **2026-08-02** — Code and pretrained checkpoints released.
- [x] **2026-08-03** — [arXiv preprint](https://arxiv.org/abs/2608.02792) and
  [project page](https://pixelup-project.vercel.app/) live.
- [x] **AAAI 2027** — PixelUp is accepted at AAAI-27.
- [ ] Evaluation code.
- [ ] Training code.

## Install

```bash
git clone https://github.com/deepankkumar/PixelUp.git
cd PixelUp

python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebook]"
```

Requires a CUDA GPU. **NATTEN must be `>=0.17,<0.20`** — the decoder head-averages the
neighborhood softmax before applying it to the values, which needs NATTEN's split
`na2d_qk` / `na2d_av` kernels. Reference environment: Python 3.12, torch 2.10 + cu128,
NATTEN 0.17.5.

Backbones download on first use from the Hugging Face hub. DINOv3 is gated — accept the
terms and `huggingface-cli login` first.

## Checkpoints

Too large for git, so they ship as Release assets:

```bash
gh release download --repo deepankkumar/PixelUp --dir weights --pattern '*.pth'
```

| Checkpoint | Semantic Encoder | Size |
| --- | --- | ---: |
| `pixelup_convnext_s.pth` | ConvNeXt-S | 213 MiB |
| `pixelup_convnext_t.pth` | ConvNeXt-T | 130 MiB |

## Usage

```python
import torch
from pixelup.models import build_upsampler
from pixelup.vfm import TargetVFM

backbone = TargetVFM("vit_base_patch16_dinov3.lvd1689m").cuda().eval()
model = build_upsampler(
    "pixelup",
    checkpoint="weights/pixelup_convnext_s.pth",
    value_dim=768,            # the backbone's channel width
).cuda().eval()

with torch.no_grad():
    lr = backbone(image_backbone_norm)              # (1, 768, 28, 28)
    hr = model(image_imagenet_norm, lr, (448, 448)) # (1, 768, 448, 448)
```

The backbone and the upsampler take **differently normalised copies of the same image**:
the backbone gets its own statistics (`backbone.config["mean"] / ["std"]`), PixelUp gets
ImageNet. RADIO backbones declare mean 0 / std 1 because their wrapper conditions raw
`[0,1]` pixels internally — feeding one an ImageNet-normalised tensor degrades the output
silently rather than raising.

### Notebook

```bash
jupyter lab notebooks/visualize.ipynb
```

Pick an image, output resolution, backbone and checkpoint; it renders a shared-basis PCA
panel and a per-pixel similarity probe.

## Results

<div align="center">
<img src="assets/qualitative.png" alt="Feature upsampling compared against JAFAR, AnyUp and NAF" width="100%">
</div>

## 👍 Acknowledgements

Many thanks to these excellent open source projects:

[NAF](https://github.com/valeoai/NAF) ·
[JAFAR](https://github.com/PaulCouairon/JAFAR) ·
[AnyUp](https://github.com/wimmerth/anyup) ·
[FeatUp](https://github.com/mhamilton723/FeatUp) ·
[NATTEN](https://github.com/SHI-Labs/NATTEN) ·
[timm](https://github.com/huggingface/pytorch-image-models) ·
[PyTorch](https://github.com/pytorch/pytorch) ·
[einops](https://github.com/arogozhnikov/einops) ·
[safetensors](https://github.com/huggingface/safetensors) ·
[OmegaConf](https://github.com/omry/omegaconf) ·
[DINOv3](https://github.com/facebookresearch/dinov3) ·
[DINOv2](https://github.com/facebookresearch/dinov2) ·
[RADIO](https://github.com/NVlabs/RADIO) ·
[Franca](https://github.com/valeoai/Franca)

NAF contributed the neighborhood-attention decoder formulation and the probing protocol,
JAFAR the image-derived query design; parts of the target-VFM wrapper are derived from
both. NATTEN provides the attention kernels the decoder is built on.

## Citation

```bibtex
@article{pixelup,
  title   = {PixelUp: Zero-Shot Semantic Feature Upsampling for Fine-Grained Vision Tasks},
  author  = {Singh, Deepank and Nihal, Anurag and Hoskere, Vedhus},
  journal = {arXiv preprint arXiv:2608.02792},
  year    = {2026}
}
```

## License

MIT — see [`LICENSE`](LICENSE). Model weights and third-party components carry their own
terms, indexed in [`NOTICE.md`](NOTICE.md).
