# Third-party notices

PixelUp itself is MIT licensed (see `LICENSE`). This file indexes what it depends on and
what it downloads at runtime.

## Runtime dependencies

| Component | Upstream | License |
| --- | --- | --- |
| PyTorch, torchvision | https://github.com/pytorch/pytorch | BSD-3-Clause |
| timm | https://github.com/huggingface/pytorch-image-models | Apache-2.0 |
| NATTEN | https://github.com/SHI-Labs/NATTEN | MIT (© 2022–2025 Ali Hassani) |
| einops | https://github.com/arogozhnikov/einops | MIT |
| safetensors | https://github.com/huggingface/safetensors | Apache-2.0 |
| OmegaConf | https://github.com/omry/omegaconf | BSD-3-Clause |

## Model weights

The PixelUp checkpoints in `weights/` are released under this repository's license. The
frozen Semantic Encoder weights they embed, and every target VFM downloaded at runtime,
remain subject to their own terms.

| Weights | Upstream | License |
| --- | --- | --- |
| DINOv3 — ConvNeXt-S / ConvNeXt-T Semantic Encoder, and the ViT-S/B/L/7B target VFMs | https://github.com/facebookresearch/dinov3 | DINOv3 License (Meta; gated repositories on the Hugging Face Hub) |
| DINOv2 (DINOv2-R target VFM) | https://github.com/facebookresearch/dinov2 | Apache-2.0 |
| RADIO (RADIOv2.5-B, C-RADIOv3-B, C-RADIOv4-SO400M) | https://github.com/NVlabs/RADIO | NVIDIA Source Code License for RADIO |
| Franca (Franca-B) | https://github.com/valeoai/Franca | Apache-2.0 code; weights under Franca RESEARCH-ONLY RAIL-AMS, non-commercial |

The target-VFM wrapper is derived from the model-loading code of the NAF and JAFAR
projects (https://github.com/valeoai/NAF, https://github.com/PaulCouairon/JAFAR), both
Apache-2.0.
