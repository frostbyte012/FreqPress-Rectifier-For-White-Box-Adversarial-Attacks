"""X14: published adversarially trained ImageNet models under standard AutoAttack, on ImageNet-Mini.

    python -m revision_eval.x14 --models Salman2020Do_R18 --limit 1000
"""
import argparse
import time

from autoattack import AutoAttack
import numpy as np
from robustbench.utils import load_model
import timm
from timm.layers import LayerNorm2d
from timm.models.swin_transformer import checkpoint_filter_fn
import torch
from torch import nn

from revision_eval import common as c
from revision_eval.run import acc

EPS = 4 / 255
# RobustBench's ImageNet preprocessing: resize to 256, center-crop 224, bilinear. These models normalize internally.
CFG = {'input_size': (3, 224, 224), 'interpolation': 'bilinear', 'mean': (0.0, 0.0, 0.0), 'std': (1.0, 1.0, 1.0), 'crop_pct': 0.875, 'crop_mode': 'center'}
# The newer models in the zoo use bicubic resizing instead. The seeded image subset is the same.
BICUBIC = {**CFG, 'interpolation': 'bicubic'}
BILINEAR_MODELS = ('Salman2020Do_R18', 'Salman2020Do_R50', 'Salman2020Do_50_2')


IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
NONE = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))


class ConvStem(nn.Module):
    """Convolutional stem of Singh et al., 2023, in place of the ViT patch projection."""

    def __init__(self, width=48, out=768):
        super().__init__()
        layers, channels = [], 3
        for scale in (1, 2, 4, 8):
            layers += [nn.Conv2d(channels, width * scale, 3, stride=2, padding=1), LayerNorm2d(width * scale, eps=1e-6), nn.GELU()]
            channels = width * scale
        self.stem = nn.Sequential(*layers, nn.Conv2d(channels, out, 1))

    def forward(self, x):
        return self.stem(x)


def convstem_vit():
    model = timm.create_model('vit_base_patch16_224', pretrained=False)
    model.patch_embed.proj = ConvStem()
    return model


def swin_base():
    return timm.create_model('swin_base_patch4_window7_224', pretrained=False)


# Newer zoo entries are built from the installed timm. Their checkpoints are read as plain tensors.
NEWER = {'Singh2023Revisiting_ViT-B-ConvStem': (convstem_vit, NONE), 'Liu2023Comprehensive_Swin-B': (swin_base, IMAGENET), 'Xu2024MIMIR_Swin-B': (swin_base, NONE)}


def load_newer(name, root):
    build, (mean, std) = NEWER[name]
    model = build()
    state = torch.load(root / 'imagenet' / 'Linf' / f'{name}.pt', map_location='cpu', weights_only=True)
    if 'Swin' in name:
        state = checkpoint_filter_fn(state, model)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if [k for k in missing if 'relative_position_index' not in k and 'attn_mask' not in k] or [k for k in unexpected if 'attn_mask' not in k and 'relative_position_index' not in k]:
        raise ValueError(f'{name} checkpoint does not fit: missing {missing[:5]}, unexpected {unexpected[:5]}')
    return c.PixelClassifier(model, mean, std)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', required=True)
    p.add_argument('--limit', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=32)
    args = p.parse_args()
    for name in args.models:
        out = c.OUT_ROOT / 'x14' / f'{name}.json'
        if out.exists():
            continue
        t = time.monotonic()
        images, y, _, manifest = c.load_split(CFG if name in BILINEAR_MODELS else BICUBIC, args.limit)
        x = images.float().div(255)
        root = c.ROOT / 'robustbench'
        model = load_newer(name, root) if name in NEWER else load_model(model_name=name, model_dir=str(root), dataset='imagenet', threat_model='Linf')
        model = model.to('cuda').eval().requires_grad_(False)
        clean_ok = c.predict(model, x, args.batch_size).eq(y)
        aa = AutoAttack(model, norm='Linf', eps=EPS, version='standard', seed=c.SEED, verbose=False, device='cuda')
        adv = aa.run_standard_evaluation(x, y, bs=args.batch_size).cpu().clamp(0, 1)
        c.check_bounds(adv, x, EPS)
        robust_ok = c.predict(model, adv, args.batch_size).eq(y)
        params = sum(p.numel() for p in model.parameters())
        c.write_json(out, {'experiment': 'x14', 'model': name, 'source': 'RobustBench', 'eps': EPS, 'version': 'standard AutoAttack', 'manifest_sha256': manifest, 'parameters': params,
                           'clean': acc(clean_ok), 'robust': acc(robust_ok), 'seconds': time.monotonic() - t})
        np.savez_compressed(c.OUT_ROOT / 'x14' / f'{name}_flags.npz', clean_ok=clean_ok.numpy(), robust_ok=robust_ok.numpy())
        print(f'{name}: clean {acc(clean_ok)["percent"]:.2f} robust {acc(robust_ok)["percent"]:.2f} ({time.monotonic() - t:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
