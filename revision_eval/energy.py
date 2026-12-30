"""Share of perturbation energy that the Butterworth filter keeps, measured on the saved X02 adversarial images (R1-1).

Energy excludes each channel's mean, as for the clean images in Section 3.5, so the two shares compare directly. Images the attack left
unchanged (those the classifier already gets wrong) are excluded. The saved images carry the 8-bit truncation that the pipeline applies.

    python -m revision_eval.energy --models deit_small vit_base resnet18 --key autoattack_eps4_255
"""
import argparse

import numpy as np
import torch

from revision_eval import common as c


def kept(x, cutoff=40, order=2):
    x = x - x.mean(dim=(-2, -1), keepdim=True)
    return (c.butterworth(x, cutoff, order).pow(2).sum(dim=(1, 2, 3)) / x.pow(2).sum(dim=(1, 2, 3)).clamp_min(1e-12))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', default=['deit_small', 'vit_base', 'resnet18'])
    p.add_argument('--key', default='autoattack_eps4_255')
    a = p.parse_args()
    out = c.OUT_ROOT / 'energy'
    for name in a.models:
        _, cfg, _ = c.load_model(name, 'cpu')
        images, _, _, manifest = c.load_split(cfg)
        adv = torch.as_tensor(np.load(c.OUT_ROOT / 'x02' / name / f'{a.key}_adv.npz')['adv'])
        assert adv.shape == images.shape
        delta_shares, clean_shares, linf = [], [], []
        for i in range(0, len(images), 256):
            x = images[i:i + 256].double().div(255)
            d = adv[i:i + 256].double().div(255) - x
            delta_shares.append(kept(d))
            clean_shares.append(kept(x))
            linf.append(d.abs().amax(dim=(1, 2, 3)))
        ds, cs, li = (torch.cat(v).numpy() for v in (delta_shares, clean_shares, linf))
        moved = li > 0
        ds = ds[moved]
        summary = lambda v: {'mean': float(v.mean()), 'p5': float(np.percentile(v, 5)), 'p95': float(np.percentile(v, 95))}
        result = {'model': name, 'key': a.key, 'n': len(cs), 'n_perturbed': int(moved.sum()), 'manifest_sha256': manifest, 'perturbation_energy_kept': summary(ds),
                  'clean_energy_kept': summary(cs), 'perturbation_linf_max': float(li.max())}
        c.write_json(out / f'{name}_{a.key}.json', result)
        print(name, {k: round(v, 4) for k, v in result['perturbation_energy_kept'].items()}, 'clean', round(result['clean_energy_kept']['mean'], 4), 'linf', round(result['perturbation_linf_max'] * 255, 2), flush=True)


if __name__ == '__main__':
    main()
