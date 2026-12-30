"""X15b: choose the FreqPress setting on images kept apart from every reported result.

The held-out images come from the full ImageNet validation set, excluding all ImageNet-Mini validation files.

    FREQPRESS_VAL=freqpress_data/imagenet/val python -m revision_eval.x15b --models deit_small vit_base
"""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image
import timm
import torch

from revision_eval import common as c
from revision_eval.run import acc

MINI = Path(os.environ.get('FREQPRESS_MINI', c.ROOT / 'imagenet-mini/val'))
EPS = 4 / 255
HELD_OUT = 2000
CUTOFFS = (10, 12, 20, 40, 80)
QUALITIES = (20, 40, 60, 70, 90)


def held_out(cfg):
    reported = {p.name for p in MINI.glob('*/*.JPEG')}
    samples = [s for s in c.flat_samples(c.VAL_DIR) if s[0].name not in reported]
    picks = sorted(np.random.default_rng(c.SEED).permutation(len(samples))[:HELD_OUT])
    samples = [samples[i] for i in picks]
    if reported & {s[0].name for s in samples}:
        raise ValueError('Held-out images overlap the reported images')
    transform = timm.data.create_transform(**cfg, is_training=False, normalize=False)

    def read(sample):
        with Image.open(sample[0]) as im:
            return torch.as_tensor(np.asarray(transform(im.convert('RGB'))))

    return torch.stack(list(c.POOL.map(read, samples))).float().div(255), torch.tensor([s[1] for s in samples]), len(reported)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', required=True, choices=c.MODELS)
    p.add_argument('--batch-size', type=int, default=48)
    args = p.parse_args()
    torch.manual_seed(c.SEED)
    for name in args.models:
        out = c.OUT_ROOT / 'x15b' / f'{name}.json'
        if out.exists():
            continue
        clf, cfg, _ = c.load_model(name, 'cuda')
        x, y, excluded = held_out(cfg)
        adv = c.pgd_final(clf, x, y, EPS, args.batch_size, 50, EPS / 4)
        c.check_bounds(adv, x, EPS)
        rows = {}
        for cutoff in CUTOFFS:
            for quality in QUALITIES:
                net = c.Defended(clf, 'identity', 'freqpress', {'cutoff': cutoff, 'order': 2, 'quality': quality}).to('cuda')
                rows[f'd{cutoff}_q{quality}'] = {'clean': acc(c.predict(net, x, args.batch_size).eq(y)), 'unaware_pgd50': acc(c.predict(net, adv, args.batch_size).eq(y))}
                print(name, cutoff, quality, round(rows[f'd{cutoff}_q{quality}']['clean']['percent'], 2), round(rows[f'd{cutoff}_q{quality}']['unaware_pgd50']['percent'], 2), flush=True)
        c.write_json(out, {'experiment': 'x15b', 'model': name, 'images': len(y), 'excluded_reported_images': excluded, 'eps': EPS, 'no_defense_clean': acc(c.predict(clf, x, args.batch_size).eq(y)),
                           'no_defense_pgd50': acc(c.predict(clf, adv, args.batch_size).eq(y)), 'settings': rows})


if __name__ == '__main__':
    main()
