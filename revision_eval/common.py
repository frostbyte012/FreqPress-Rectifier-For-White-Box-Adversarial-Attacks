"""Corrected evaluation protocol for the JPDC revision.

Every model gets its own checkpoint preprocessing and normalization, in one place, so the clean,
attacked and defended branches see the same inputs. Labels are ground truth. Perturbations are bounded
in [0,1] pixel space before normalization. Reported accuracy always comes from the real pipeline.
"""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
from scipy.io import loadmat
import timm
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

from defenses.freqpress import butterworth_low_pass_filter, webp_compression

# Everything (data, results, third-party code and weights) lives under FREQPRESS_ROOT unless set separately.
ROOT = Path(os.environ.get('FREQPRESS_ROOT', 'freqpress_data'))
VAL_DIR = Path(os.environ.get('FREQPRESS_VAL', ROOT / 'imagenet-mini/val'))
FULL_VAL = Path(os.environ.get('FREQPRESS_FULL_VAL', ROOT / 'imagenet/val'))
OUT_ROOT = Path(os.environ.get('FREQPRESS_OUT', ROOT / 'results'))
SEED = 42
DEFENSE = {'cutoff': 40, 'order': 2, 'quality': 70}

# timm's default tag for each name used by attacks/*_evaluation.py, written out so the weights are explicit.
MODELS = {
    'deit_small': 'deit_small_patch16_224.fb_in1k',
    'deit_base': 'deit_base_patch16_224.fb_in1k',
    'vit_small': 'vit_small_patch16_224.augreg_in21k_ft_in1k',
    'vit_base': 'vit_base_patch16_224.augreg2_in21k_ft_in1k',
    'resnet18': 'resnet18.a1_in1k',
    'resnet50': 'resnet50.tv_in1k',
    'resnet152': 'resnet152.a1_in1k',
}

POOL = ThreadPoolExecutor(int(os.environ.get('FREQPRESS_THREADS', '8')))


class PixelClassifier(nn.Module):
    """Classifier that takes [0,1] RGB and normalizes exactly once."""

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def load_model(name, device):
    model = timm.create_model(MODELS[name], pretrained=True).eval().requires_grad_(False)
    cfg = timm.data.resolve_model_data_config(model)
    if tuple(cfg['input_size'][1:]) != (224, 224):
        raise ValueError(f'{name} does not take 224x224 input: {cfg}')
    weights = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        weights.update(key.encode())
        weights.update(value.cpu().numpy().tobytes())
    return PixelClassifier(model, cfg['mean'], cfg['std']).to(device).eval(), cfg, weights.hexdigest()


def flat_samples(val_dir):
    """Full ILSVRC2012 val in one flat folder. The devkit lists labels as ILSVRC IDs, in file-name order."""
    data = val_dir.parent / 'devkit/ILSVRC2012_devkit_t12/data'
    synsets = loadmat(data / 'meta.mat', squeeze_me=True)['synsets']
    wnid = {int(r[0]): str(r[1]) for r in synsets if int(r[4]) == 0}
    index = {w: i for i, w in enumerate(sorted(wnid.values()))}
    labels = [index[wnid[int(line)]] for line in (data / 'ILSVRC2012_validation_ground_truth.txt').read_text().split()]
    files = sorted(val_dir.glob('ILSVRC2012_val_*.JPEG'))
    if len(files) != 50000 or len(labels) != 50000 or len(index) != 1000:
        raise ValueError(f'Expected 50000 images and 1000 classes, found {len(files)}, {len(labels)}, {len(index)}')
    return list(zip(files, labels))


def load_split(cfg, limit=None):
    """Whole ImageNet-Mini val split as uint8 tensors. Sorted synset folders give the 1000-class index."""
    folders = sorted(d for d in VAL_DIR.iterdir() if d.is_dir())
    if folders and len(folders) != 1000:
        raise ValueError(f'Expected 1000 class folders, found {len(folders)}')
    samples = [(p, i) for i, d in enumerate(folders) for p in sorted(d.iterdir())] if folders else flat_samples(VAL_DIR)
    if limit:
        samples = [samples[i] for i in sorted(np.random.default_rng(SEED).permutation(len(samples))[:limit])]
    transform = timm.data.create_transform(**cfg, is_training=False, normalize=False)

    def read(sample):
        with Image.open(sample[0]) as im:
            return torch.as_tensor(np.asarray(transform(im.convert('RGB'))))

    images = torch.stack(list(POOL.map(read, samples)))
    if images.dtype != torch.uint8 or images.shape[1:] != (3, 224, 224):
        raise ValueError(f'Unexpected image tensor {images.dtype} {images.shape}')
    labels = torch.tensor([s[1] for s in samples])
    manifest = hashlib.sha256('\n'.join(f'{p.parent.name}/{p.name}:{y}' for p, y in samples).encode()).hexdigest()
    return images, labels, [f'{p.parent.name}/{p.name}' for p, _ in samples], manifest


PIPELINES = {
    'freqpress': lambda im, d: webp_compression(butterworth_low_pass_filter(im, d['cutoff'], d['order']), d['quality']),
    'filter': lambda im, d: butterworth_low_pass_filter(im, d['cutoff'], d['order']),
    'webp': lambda im, d: webp_compression(im, d['quality']),
    'webp_filter': lambda im, d: butterworth_low_pass_filter(webp_compression(im, d['quality']).convert('RGB'), d['cutoff'], d['order']),
}


def apply_pipeline(x, pipeline='freqpress', settings=DEFENSE):
    """The real defense on a [N,3,H,W] float batch. Uses the original functions, including their 8-bit steps."""
    to_pil = transforms.ToPILImage()
    fn = PIPELINES[pipeline]
    device, arrays = x.device, x.detach().cpu().clamp(0, 1)

    def one(t):
        return np.asarray(fn(to_pil(t), settings).convert('RGB')).copy()

    out = np.stack(list(POOL.map(one, arrays)))
    return torch.from_numpy(out).permute(0, 3, 1, 2).float().div(255).to(device)


def butterworth(x, cutoff=40, order=2):
    """Differentiable form of the filter, used on the backward pass only."""
    h, w = x.shape[-2:]
    y = torch.arange(h, device=x.device, dtype=x.dtype) - h // 2
    z = torch.arange(w, device=x.device, dtype=x.dtype) - w // 2
    mask = 1 / (1 + ((y[:, None] ** 2 + z[None, :] ** 2).sqrt() / cutoff) ** (2 * order))
    spectrum = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
    return torch.fft.ifft2(torch.fft.ifftshift(spectrum * mask, dim=(-2, -1))).real


class Defended(nn.Module):
    """Real pipeline forward. On the backward pass, surrogate='filter' differentiates the filter exactly and
    treats the 8-bit steps and WebP as identity; surrogate='identity' treats the whole pipeline as identity."""

    def __init__(self, classifier, surrogate='filter', pipeline='freqpress', settings=DEFENSE):
        super().__init__()
        self.classifier, self.surrogate, self.pipeline, self.settings = classifier, surrogate, pipeline, settings

    def forward(self, x):
        actual = apply_pipeline(x, self.pipeline, self.settings)
        if torch.is_grad_enabled() and x.requires_grad:
            if self.surrogate == 'filter' and self.pipeline != 'webp':
                s = butterworth(x, self.settings['cutoff'], self.settings['order'])
            else:
                s = x
            actual = s + (actual - s).detach()
        return self.classifier(actual)


@torch.no_grad()
def predict(net, x, batch_size):
    """Top-1 predictions on x, batch by batch, on the device of the batches the net expects."""
    device = next(net.parameters()).device
    return torch.cat([net(x[i:i + batch_size].to(device)).argmax(1).cpu() for i in range(0, len(x), batch_size)])


def check_bounds(adv, clean, eps):
    """Raise if any image leaves [0,1] or the Linf ball. Returns the per-image Linf."""
    norms = (adv - clean).flatten(1).abs().amax(1)
    if not torch.isfinite(adv).all() or adv.min() < 0 or adv.max() > 1 or norms.max() > eps + 1e-5:
        raise ValueError(f'Bound violation: max Linf {norms.max():.6f} for eps {eps:.6f}')
    return norms


def input_grad(net, x, y):
    x = x.detach().requires_grad_(True)
    loss = F.cross_entropy(net(x), y, reduction='sum')
    return torch.autograd.grad(loss, x)[0]


def fgsm(net, x, y, eps, batch_size):
    device = next(net.parameters()).device
    out = []
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        out.append((xb + eps * input_grad(net, xb, yb).sign()).clamp(0, 1).cpu())
    return torch.cat(out)


def ifgsm(net, x, y, eps, batch_size, steps=10):
    """Basic iterative method with step eps/steps, no random start."""
    device = next(net.parameters()).device
    out = []
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        adv = xb.clone()
        for _ in range(steps):
            adv = adv + (eps / steps) * input_grad(net, adv, yb).sign()
            adv = torch.min(torch.max(adv, xb - eps), xb + eps).clamp(0, 1)
        out.append(adv.cpu())
    return torch.cat(out)


def pgd_final(net, x, y, eps, batch_size, steps, alpha, seed=SEED):
    """Standard PGD with one random start, returning the last iterate. Used on the bare classifier."""
    device = next(net.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        adv = (xb + (torch.rand(xb.shape, device=device, generator=gen) * 2 - 1) * eps).clamp(0, 1)
        for _ in range(steps):
            adv = adv + alpha * input_grad(net, adv, yb).sign()
            adv = torch.min(torch.max(adv, xb - eps), xb + eps).clamp(0, 1)
        out.append(adv.cpu())
    return torch.cat(out)


def pgd_break(net, x, y, eps, batch_size, steps, alpha, restarts, seed=SEED, project=None):
    """PGD that searches for failures: each image stops as soon as the real forward pass misclassifies it,
    and later restarts attack only the survivors. Returns witnesses, with clean images for survivors.
    `project` optionally maps a perturbation into a restricted set, such as a frequency band."""
    device = next(net.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    best = x.clone()
    alive = predict(net, x, batch_size).eq(y)

    def bound(xb, delta):
        delta = project(delta) if project else delta
        return (xb + delta.clamp(-eps, eps)).clamp(0, 1)

    for _ in range(restarts):
        idx = alive.nonzero().flatten()
        for start in range(0, len(idx), batch_size):
            batch = idx[start:start + batch_size]
            xb, yb = x[batch].to(device), y[batch].to(device)
            adv = bound(xb, (torch.rand(xb.shape, device=device, generator=gen) * 2 - 1) * eps)
            keep = torch.arange(len(batch), device=device)
            for step in range(steps + 1):
                z = adv.detach().requires_grad_(True)
                logits = net(z)
                wrong = logits.argmax(1).ne(yb[keep])
                if wrong.any():
                    done = batch.to(device)[keep[wrong]].cpu()
                    best[done] = adv[wrong].detach().cpu()
                    alive[done] = False
                    if wrong.all():
                        break
                if step == steps:
                    break
                grad = torch.autograd.grad(F.cross_entropy(logits, yb[keep], reduction='sum'), z)[0]
                adv = bound(xb[keep], adv.detach() + alpha * grad.sign() - xb[keep])[~wrong]
                keep = keep[~wrong]
    return best


def provenance(name, cfg, weights, manifest, extra=None):
    root = Path(__file__).resolve().parent.parent
    files = sorted(root.glob('revision_eval/*.py')) + [root / 'defenses/freqpress.py']
    return {
        'model': name, 'timm_tag': MODELS[name], 'weights_sha256': weights, 'data_config': {k: cfg[k] for k in ('input_size', 'interpolation', 'mean', 'std', 'crop_pct', 'crop_mode')},
        'val_dir': str(VAL_DIR), 'manifest_sha256': manifest, 'defense': DEFENSE, 'seed': SEED,
        'git_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True).stdout.strip(),
        'source_sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        'torch': torch.__version__, 'timm': timm.__version__, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'started': time.strftime('%Y-%m-%d %H:%M:%S'), **(extra or {}),
    }


def save_witnesses(path, adv):
    """Store what the defense would receive: the same truncation to 8 bits that its first step applies."""
    np.savez_compressed(path, adv=(adv.clamp(0, 1) * 255).byte().numpy())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)
