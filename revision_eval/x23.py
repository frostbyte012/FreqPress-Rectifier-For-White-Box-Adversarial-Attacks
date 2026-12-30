"""X23: defense-unaware standard AutoAttack at 4/255 for randomized smoothing and PatchCleanser, for Table 7.

Same 1,000 images, weights and official prediction code as X20, which only has PGD-50 for these two.
    python -m revision_eval.x23
"""
import numpy as np
import torch
from autoattack import AutoAttack

from revision_eval import common as c
from revision_eval import x20

NOTE = {'attack': 'standard AutoAttack', 'eps': '4/255', 'setting': 'defense-unaware, crafted on the base classifier'}


def patchcleanser():
    clf, cfg, _ = c.load_model('deit_small', 'cuda')
    _, y, _, _ = x20.load_images(cfg)
    subset = np.sort(np.random.default_rng(c.SEED).permutation(3923)[:x20.LIMIT])
    adv = torch.from_numpy(np.load(c.OUT_ROOT / 'x02/deit_small/autoattack_eps4_255_adv.npz')['adv'][subset]).float().div(255)
    bare = c.predict(clf, adv, 64).eq(y)
    assert bare.sum() == 0, 'saved images and labels are misaligned'
    folder = x20.out_dir('pc', 'deit_small')
    x20.step(folder, 'unaware_autoattack', lambda: (x20.double_masking(clf, adv, x20.mask_set(), 48).eq(y), {**NOTE, 'bare': c.acc(bare) if hasattr(c, 'acc') else x20.acc(bare)}))
    plain = x20.out_dir('rs_plain', 'deit_small_sigma0.25')
    x20.step(plain, 'unaware_autoattack', lambda: (x20.smoothed_predict(clf, adv, 0.25, seed=c.SEED + 1).eq(y), NOTE))


def smoothing(sigma):
    clf = x20.cohen_model(sigma).to('cuda')
    x, y, _, _ = x20.load_images(x20.BILINEAR)
    folder = x20.out_dir('rs', f'sigma{sigma:.2f}')

    def attack():
        aa = AutoAttack(clf, norm='Linf', eps=x20.EPS, version='standard', seed=c.SEED, verbose=False, device='cuda')
        adv = aa.run_standard_evaluation(x, y, bs=64).detach().cpu()
        c.check_bounds(adv, x, x20.EPS)
        return x20.smoothed_predict(clf, adv, sigma, seed=c.SEED + 1).eq(y), {**NOTE, 'bare': x20.acc(c.predict(clf, adv, 64).eq(y))}
    x20.step(folder, 'unaware_autoattack', attack)


if __name__ == '__main__':
    patchcleanser()
    for s in (0.25, 0.50):
        smoothing(s)
