"""X17: Table 3 datasets with the authors' ResNet-18 checkpoints, reporting attack success and norms (R1-9, R5-3, R6-5).

Model, normalization wrapper and defense follow the authors' AdvanceAttack/mnist.py and cifar.py. Attacks use true labels.
`cw_default` is torchattacks.CW with its defaults, as those scripts ran it (c=1, kappa=0, 50 steps); `cw_1000` runs 1,000 steps,
`cw_c10` and `cw_c100` raise c, and `cw_k20` also asks for high confidence (kappa=20). DeepFool and the 1,000-step runs use a seeded 2,000 images. `aware_*` attack through the pipeline, with the identity on the backward pass for the whole pipeline.

    python -m revision_eval.x17 --datasets mnist fashionmnist cifar10 cifar100
"""
import argparse
import io
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchattacks
from torchvision import datasets, transforms
from torchvision.models import resnet18

from revision_eval import common as c
from revision_eval.run import acc

CKPT = Path(os.environ.get('FREQPRESS_CKPT', c.ROOT / 'checkpoints_resnet18_4datasets'))
DATA = str(c.ROOT / 'data_small')
SPECS = {
    'mnist': (datasets.MNIST, 10, (0.1307,) * 3, (0.3081,) * 3, (6, 7), 6, 0.3),
    'fashionmnist': (datasets.FashionMNIST, 10, (0.2860,) * 3, (0.3530,) * 3, (6, 7), 6, 0.3),
    'cifar10': (datasets.CIFAR10, 10, (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010), (7, 10), 10, 8 / 255),
    'cifar100': (datasets.CIFAR100, 100, (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), (7, 10), 10, 8 / 255),
}
BATCH = 256


class Normalized(nn.Module):
    """Same buffers as NormalizedModel in the authors' scripts, so their state_dict loads unchanged."""

    def __init__(self, base, mean, std):
        super().__init__()
        self.base = base
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.base((x - self.mean) / self.std)


def build(name, device):
    _, classes, mean, std, _, _, _ = SPECS[name]
    base = resnet18(weights=None)
    base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    base.maxpool = nn.Identity()
    base.fc = nn.Linear(base.fc.in_features, classes)
    model = Normalized(base, mean, std).to(device)
    model.load_state_dict(torch.load(CKPT / f'resnet18_{name}.pt', map_location=device, weights_only=True))
    return model.eval()


def load_test(name):
    cls = SPECS[name][0]
    ds = cls(root=DATA, train=False, download=True)
    x = torch.as_tensor(np.asarray(ds.data)).float().div(255)
    x = x.unsqueeze(1).repeat(1, 3, 1, 1) if x.dim() == 3 else x.permute(0, 3, 1, 2)
    return x, torch.as_tensor(np.asarray(ds.targets))


def defend_one(image, cutoff, quality=70, order=2):
    """The authors' butterworth_low_pass_filter and webp_compression, on one HWC uint8 array."""
    arr = image.astype(np.float32) / 255.0
    h, w, _ = arr.shape
    y, x = np.mgrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    mask = 1.0 / (1.0 + (np.sqrt(x ** 2 + y ** 2) / float(cutoff)) ** (2 * order))
    out = np.zeros_like(arr)
    for ch in range(3):
        out[:, :, ch] = np.real(np.fft.ifft2(np.fft.ifftshift(np.fft.fftshift(np.fft.fft2(arr[:, :, ch])) * mask)))
    buffer = io.BytesIO()
    Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).save(buffer, format='WEBP', quality=quality)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert('RGB'))


def defend(x, cutoff):
    arrays = (x.detach().cpu().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1)).numpy()
    done = list(c.POOL.map(lambda a: defend_one(a, cutoff), arrays))
    return torch.as_tensor(np.stack(done)).permute(0, 3, 1, 2).float().div(255)


class Pipeline(nn.Module):
    """Real pipeline going forward, identity going backward."""

    def __init__(self, model, cutoff):
        super().__init__()
        self.model, self.cutoff = model, cutoff

    def forward(self, x):
        return self.model(x + (defend(x, self.cutoff).to(x.device) - x).detach())


@torch.no_grad()
def predict(model, x, device):
    return torch.cat([model(x[i:i + BATCH].to(device)).argmax(1).cpu() for i in range(0, len(x), BATCH)])


def norms(adv, x):
    d = (adv - x).flatten(1)
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    return {'l2_quantiles_5_25_50_75_95': torch.quantile(d.norm(dim=1), torch.tensor(q)).tolist(),
            'linf_quantiles_5_25_50_75_95': torch.quantile(d.abs().amax(1), torch.tensor(q)).tolist()}


def craft(attack, x, y, device):
    out = [attack(x[i:i + BATCH].to(device), y[i:i + BATCH].to(device)).detach().cpu().clamp(0, 1) for i in range(0, len(x), BATCH)]
    return torch.cat(out)


def run(name, device, out_root, limit, skip=()):
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    model = build(name, device)
    x, y = load_test(name)
    if limit:
        x, y = x[:limit], y[:limit]
    _, _, _, _, cutoffs, primary, eps = SPECS[name]
    torch.manual_seed(42)
    clean = predict(model, x, device).eq(y)
    defended_clean = {str(d): predict(model, defend(x, d), device).eq(y) for d in cutoffs}
    c.write_json(out / 'clean.json', {'dataset': name, 'n': len(y), 'clean': acc(clean), 'defended_clean': {k: acc(v) for k, v in defended_clean.items()}, 'cutoffs': cutoffs, 'primary_cutoff': primary, 'checkpoint': str(CKPT / f'resnet18_{name}.pt')})
    print(name, 'clean', acc(clean)['percent'], {k: round(acc(v)['percent'], 2) for k, v in defended_clean.items()}, flush=True)
    sub = torch.randperm(len(y), generator=torch.Generator().manual_seed(42))[:min(2000, len(y))]
    aware_sub = sub[:1000]
    jobs = [
        ('cw_default', lambda: torchattacks.CW(model), None, False),
        ('deepfool', lambda: torchattacks.DeepFool(model), sub, False),
        ('cw_1000', lambda: torchattacks.CW(model, c=1, kappa=0, steps=1000, lr=0.01), sub, False),
        ('cw_c10', lambda: torchattacks.CW(model, c=10, kappa=0, steps=1000, lr=0.01), sub, False),
        ('cw_c100', lambda: torchattacks.CW(model, c=100, kappa=0, steps=1000, lr=0.01), sub, False),
        ('cw_k20', lambda: torchattacks.CW(model, c=100, kappa=20, steps=1000, lr=0.01), sub, False),
        ('pgd50', lambda: torchattacks.PGD(model, eps=eps, alpha=eps / 4, steps=50), None, False),
        ('pgd50_8_255', lambda: torchattacks.PGD(model, eps=8 / 255, alpha=2 / 255, steps=50), None, False),
        ('aware_pgd50', lambda: torchattacks.PGD(Pipeline(model, primary).to(device), eps=eps, alpha=eps / 4, steps=50), aware_sub, True),
        ('aware_cw', lambda: torchattacks.CW(Pipeline(model, primary).to(device), c=1, kappa=0, steps=200, lr=0.01), aware_sub, True),
    ]
    for key, make, idx, aware in jobs:
        path = out / f'{key}.json'
        if key in skip or path.exists() or (key == 'pgd50_8_255' and abs(eps - 8 / 255) < 1e-9):
            continue
        t = time.monotonic()
        xs, ys = (x, y) if idx is None else (x[idx], y[idx])
        adv = craft(make(), xs, ys, device)
        ok_clean = predict(model, xs, device).eq(ys)
        after = predict(model, adv, device).eq(ys)
        scores = {str(d): predict(model, defend(adv, d), device).eq(ys) for d in cutoffs}
        success = (ok_clean & ~after).sum().item() / max(1, ok_clean.sum().item()) * 100
        c.write_json(path, {'dataset': name, 'attack': key, 'n': len(ys), 'aware': aware, 'primary_cutoff': primary, 'clean_on_set': acc(ok_clean),
                            'success_on_clean_correct_pct': success, 'norms': norms(adv, xs), 'after_attack_bare': acc(after),
                            'after_attack_defended': {k: acc(v) for k, v in scores.items()},
                            'defended_clean_on_set': {str(d): acc(predict(model, defend(xs, d), device).eq(ys)) for d in cutoffs}, 'seconds': time.monotonic() - t})
        print(f"  {key}: success {success:.2f}% bare {acc(after)['percent']:.2f}", {k: round(acc(v)['percent'], 2) for k, v in scores.items()}, f'{time.monotonic() - t:.0f}s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', choices=SPECS, default=list(SPECS))
    p.add_argument('--limit', type=int, default=None, help='Smoke runs only')
    p.add_argument('--skip', nargs='*', default=[], help='Jobs left to another process')
    a = p.parse_args()
    root = c.OUT_ROOT / 'x17'
    if a.limit:
        root = c.ROOT / 'smoke/x17'
    for name in a.datasets:
        run(name, 'cuda', root, a.limit, a.skip)


if __name__ == '__main__':
    main()
