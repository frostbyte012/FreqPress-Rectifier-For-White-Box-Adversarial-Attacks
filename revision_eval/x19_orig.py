"""PGD under the protocol of the submitted scripts, to explain the gap to the corrected re-run in R1 and the Verification section.

Follows the authors' AdvanceAttack/pgd.py and latest_results3.py: direct resize to 224, attack on the classifier without normalization,
predicted labels, alpha = min(2/255, eps/10). Scores FreqPress both ways those scripts did it, with and without ImageNet normalization.

    python -m revision_eval.x19_orig --model deit_small --images 5000
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import timm
import torch
import torchattacks
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from revision_eval import common as c
from revision_eval.x17 import defend_one

OUT = c.OUT_ROOT / 'x19_orig'
TAGS = {'deit_small': 'deit_small_patch16_224', 'resnet18': 'resnet18'}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
POOL = ThreadPoolExecutor(8)


class Squashed(Dataset):
    def __init__(self, samples):
        self.samples, self.t = samples, transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        with Image.open(self.samples[i][0]) as im:
            return self.t(im.convert('RGB')), self.samples[i][1]


def defended(x):
    arrays = x.detach().cpu().clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).numpy()
    return torch.as_tensor(np.stack(list(POOL.map(lambda a: defend_one(a, 40), arrays)))).permute(0, 3, 1, 2).float().div(255)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='deit_small', choices=TAGS)
    p.add_argument('--images', type=int, default=5000)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = 'cuda'
    model = timm.create_model(TAGS[a.model], pretrained=True).to(device).eval()
    mean, std = MEAN.to(device), STD.to(device)
    samples = c.flat_samples(c.VAL_DIR)
    idx = torch.randperm(len(samples), generator=torch.Generator().manual_seed(42))[:a.images].tolist()
    loader = DataLoader(Squashed([samples[i] for i in idx]), batch_size=128, num_workers=8, shuffle=False)
    for eps in (0, 0.05, 0.10, 0.15):
        torch.manual_seed(42)
        attack = torchattacks.PGD(model, eps=eps, alpha=min(2 / 255, eps / 10), steps=10) if eps else None
        n = bare = norm = plain = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                pred = model(x).argmax(1)
            adv = attack(x, pred) if attack else x
            d = defended(adv).to(device)
            with torch.no_grad():
                bare += model(adv).argmax(1).eq(y).sum().item()
                plain += model(d).argmax(1).eq(y).sum().item()
                norm += model((d - mean) / std).argmax(1).eq(y).sum().item()
            n += y.size(0)
        r = {'model': a.model, 'eps': eps, 'images': n, 'bare_unnormalized_pct': 100 * bare / n, 'freqpress_unnormalized_pct': 100 * plain / n, 'freqpress_normalized_pct': 100 * norm / n}
        (OUT / f'{a.model}_eps{eps:.2f}.json').write_text(json.dumps(r, indent=1))
        print(r, flush=True)


if __name__ == '__main__':
    main()
