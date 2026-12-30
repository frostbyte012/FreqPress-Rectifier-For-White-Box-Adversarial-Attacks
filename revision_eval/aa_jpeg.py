"""JPEG (q=75, the setting of the black-box table) on the saved X02 AutoAttack images at 4/255, crafted on the undefended classifier.

    python -m revision_eval.aa_jpeg
"""
import numpy as np
import torch

from revision_eval import common as c
from revision_eval import more  # registers the jpeg pipeline
from revision_eval.run import acc


def main():
    torch.set_grad_enabled(False)
    out = {}
    for name in ('deit_small', 'vit_base', 'resnet18'):
        clf, cfg, _ = c.load_model(name, 'cuda')
        images, y, _, manifest = c.load_split(cfg)
        adv = torch.from_numpy(np.load(c.OUT_ROOT / 'x02' / name / 'autoattack_eps4_255_adv.npz')['adv']).float().div(255)
        x = images.float().div(255)
        c.check_bounds(adv, x, 4 / 255 + 1 / 255)  # saved as 8-bit, so allow one gray level
        net = c.Defended(clf, 'identity', 'jpeg', {'quality': 75}).cuda()
        out[name] = {'clean': acc(c.predict(net, x, 64).eq(y)), 'autoattack': acc(c.predict(net, adv, 64).eq(y)), 'manifest_sha256': manifest}
        print(name, round(out[name]['clean']['percent'], 2), round(out[name]['autoattack']['percent'], 2), flush=True)
    c.write_json(c.OUT_ROOT / 'x02' / 'jpeg_q75_autoattack_eps4_255.json', out)


if __name__ == '__main__':
    main()
