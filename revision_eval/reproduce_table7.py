"""Reproduce the FreqPress row of the comparison table (DeiT-Small, AutoAttack at 4/255): 57.13% robust, 67.53% clean.

This repeats the submitted script AdvanceAttack/latest_results3.py step by step, including its choices:
  - images resized straight to 224x224, pixels in [0, 1]
  - the attack is torchattacks.AutoAttack(model, eps=4/255) with its defaults, crafted on the bare classifier
    (defense-unaware), fed unnormalized pixels, and aimed at the classifier's own predicted labels
  - the attacked image goes through Butterworth (D0=40, n=2) then WebP (q=70), is ImageNet-normalized, and is
    scored against the true label
  - "clean" is the same pipeline without the attack

The submitted numbers used all 50,000 ImageNet validation images. A random subset gives a quick check, with
a 95% interval printed beside each value.

    # quick random check on 500 full-validation images
    python -m revision_eval.reproduce_table7 --n 500 --seed 1
    # full run, as submitted (slow)
    python -m revision_eval.reproduce_table7 --n 0
    # ImageNet-Mini instead
    python -m revision_eval.reproduce_table7 --data-dir freqpress_data/imagenet-mini/val --n 500
"""
import argparse
import os
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset
from torchattacks import AutoAttack
from torchvision import transforms

FULL_VAL = os.environ.get('FREQPRESS_FULL_VAL', 'freqpress_data/imagenet/val')
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SUBMITTED = {'robust': 57.13, 'clean': 67.53}


# ---- FreqPress, copied from latest_results3.py ----
def normalize_tensor(x):
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def webp_compression(img, quality=70):
    buffer = io.BytesIO()
    img.save(buffer, format='WEBP', quality=quality)
    buffer.seek(0)
    return Image.open(buffer)


def butterworth_low_pass_filter(img, cutoff=40, order=2):
    img_np = np.array(img).astype(float) / 255.0
    filtered = np.zeros_like(img_np)
    rows, cols = img_np.shape[0], img_np.shape[1]
    crow, ccol = rows // 2, cols // 2
    y, x = np.mgrid[-crow:rows - crow, -ccol:cols - ccol]
    mask = 1 / (1 + (np.sqrt(x ** 2 + y ** 2) / float(cutoff)) ** (2 * int(order)))
    for ch in range(img_np.shape[2]):
        shifted = np.fft.fftshift(np.fft.fft2(img_np[:, :, ch])) * mask
        filtered[:, :, ch] = np.real(np.fft.ifft2(np.fft.ifftshift(shifted)))
    return Image.fromarray((np.clip(filtered, 0, 1) * 255).astype(np.uint8))


def freqpress(x, cutoff=40, order=2, quality=70):
    out = []
    for i in range(x.size(0)):
        pil = transforms.ToPILImage()(x[i].detach().cpu().clamp(0, 1))
        pil = webp_compression(butterworth_low_pass_filter(pil, cutoff, order), quality)
        out.append(transforms.ToTensor()(pil))
    return normalize_tensor(torch.stack(out).to(x.device))


# ---- data ----
def samples_for(data_dir):
    """Class folders (ImageNet-Mini, or an ImageFolder copy of the validation set), or the flat 50,000-image folder with the devkit labels."""
    root = Path(data_dir)
    folders = sorted(d for d in root.iterdir() if d.is_dir())
    if folders:
        return [(p, i) for i, d in enumerate(folders) for p in sorted(d.iterdir())]
    meta = root.parent / 'devkit/ILSVRC2012_devkit_t12/data'
    synsets = loadmat(meta / 'meta.mat', squeeze_me=True)['synsets']
    wnid = {int(r[0]): str(r[1]) for r in synsets if int(r[4]) == 0}
    index = {w: i for i, w in enumerate(sorted(wnid.values()))}
    labels = [index[wnid[int(v)]] for v in (meta / 'ILSVRC2012_validation_ground_truth.txt').read_text().split()]
    return list(zip(sorted(root.glob('ILSVRC2012_val_*.JPEG')), labels))


class Images(Dataset):
    def __init__(self, samples):
        self.samples = samples
        self.t = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        with Image.open(self.samples[i][0]) as im:
            return self.t(im.convert('RGB')), self.samples[i][1]


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.96, k / n
    d = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (mid - half), 100 * (mid + half))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', default=FULL_VAL)
    p.add_argument('--n', type=int, default=500, help='random images to use; 0 = all')
    p.add_argument('--seed', type=int, default=0, help='which random subset')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', default=None, help='optional JSON file for the result')
    args = p.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    samples = samples_for(args.data_dir)
    if args.n:
        pick = np.sort(np.random.default_rng(args.seed).choice(len(samples), min(args.n, len(samples)), replace=False))
        samples = [samples[i] for i in pick]
    loader = DataLoader(Images(samples), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == 'cuda')

    model = timm.create_model('deit_small_patch16_224', pretrained=True).to(device).eval()
    attack = AutoAttack(model, eps=4 / 255)
    print(f'{len(samples)} images from {args.data_dir}, device {device}', flush=True)

    bare = clean = robust = total = 0
    start = time.time()
    for b, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            pred = model(x).argmax(1)
            clean += (model(freqpress(x)).argmax(1) == y).sum().item()
        x_adv = attack(x, pred)
        with torch.no_grad():
            robust += (model(freqpress(x_adv)).argmax(1) == y).sum().item()
        bare += (pred == y).sum().item()
        total += len(y)
        print(f'  batch {b + 1}/{len(loader)}: {total} images, robust {100 * robust / total:.2f}%, clean {100 * clean / total:.2f}%, {time.time() - start:.0f}s', flush=True)

    result = {'images': total, 'data_dir': args.data_dir, 'seed': args.seed,
              'no_defense_clean': 100 * bare / total, 'freqpress_clean': 100 * clean / total, 'freqpress_robust': 100 * robust / total,
              'freqpress_clean_ci95': wilson(clean, total), 'freqpress_robust_ci95': wilson(robust, total), 'submitted': SUBMITTED}
    print('\nFreqPress, DeiT-Small, AutoAttack 4/255 (defense-unaware)')
    print(f"  robust accuracy {result['freqpress_robust']:.2f}%  (95% CI {result['freqpress_robust_ci95'][0]:.2f} to {result['freqpress_robust_ci95'][1]:.2f})   submitted 57.13%")
    print(f"  clean accuracy  {result['freqpress_clean']:.2f}%  (95% CI {result['freqpress_clean_ci95'][0]:.2f} to {result['freqpress_clean_ci95'][1]:.2f})   submitted 67.53%")
    print(f"  no defense clean {result['no_defense_clean']:.2f}%   submitted 75.92%")
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
