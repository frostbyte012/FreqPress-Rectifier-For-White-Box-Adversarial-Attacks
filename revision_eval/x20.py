"""X20: randomized smoothing, feature denoising and PatchCleanser against FreqPress, on the same images.

The plan, fixed before any result, is in revision_eval/X20_PLAN.md.

    python -m revision_eval.x20 rs --sigma 0.25
    python -m revision_eval.x20 rs_plain --models deit_small --sigma 0.25
    python -m revision_eval.x20 fd
    python -m revision_eval.x20 fd_check
    python -m revision_eval.x20 pc --models deit_base vit_base deit_small masked_vit
    python -m revision_eval.x20 pc_patchfool
    python -m revision_eval.x20 fp --models resnet50 resnet152
    python -m revision_eval.x20 fp_subset
    python -m revision_eval.x20 cost
"""
import argparse
from argparse import Namespace
import importlib.util
import math
import statistics
import sys
import time

from autoattack import AutoAttack
from fvcore.nn import FlopCountAnalysis
import numpy as np
from PIL import Image
import scipy.stats
import timm
import torch
from torch import nn
from torch.nn import functional as F
import torchvision
from torchvision import transforms

from revision_eval import common as c
from revision_eval import more, run as runner, x14
from revision_eval.run import acc

EPS = 4 / 255
LIMIT = 1000
CERTIFY_IMAGES = 500
CLASSES = 1000
WEIGHTS = c.ROOT / 'third_party_weights'
IMAGENET = x14.IMAGENET
BICUBIC, BILINEAR = x14.BICUBIC, x14.CFG

# The official repositories, unmodified, at these commits.
THIRD_PARTY = c.ROOT / 'third_party'
COMMITS = {'locuslab/smoothing': '78a4d949e4f627d000a78908e001f8ca66c92943', 'inspire-group/PatchCleanser': '6ec448862611386abb8f084645409256520ccad7',
           'facebookresearch/ImageNet-Adversarial-Training': '1ad68f08b8533083b0b8823ac3fd85cede191646'}
sys.path.append(str(THIRD_PARTY / 'pylib'))
# core.py was written for an older SciPy, which still had binom_test. Same two-sided test under its new name.
scipy.stats.binom_test = lambda k, n, p=0.5: scipy.stats.binomtest(int(k), int(n), p).pvalue
sys.path.insert(0, str(THIRD_PARTY / 'smoothing/code'))
from architectures import get_architecture  # noqa: E402
from core import Smooth  # noqa: E402
sys.path.pop(0)


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pc_defense = _load_file('pc_defense', THIRD_PARTY / 'PatchCleanser/utils/defense.py')
pc_setup = _load_file('pc_setup', THIRD_PARTY / 'PatchCleanser/utils/setup.py')


def out_dir(*parts):
    path = c.OUT_ROOT.joinpath('x20', *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def step(folder, key, fn):
    """Run fn once. It returns (flags, extra), which are saved so that a restart skips the work."""
    json_path, flags_path = folder / f'{key}.json', folder / f'{key}_flags.npz'
    if json_path.exists():
        return torch.from_numpy(np.load(flags_path)['ok'])
    t = time.monotonic()
    flags, extra = fn()
    np.savez_compressed(flags_path, ok=flags.numpy())
    c.write_json(json_path, {'key': key, 'accuracy': acc(flags), 'seconds': time.monotonic() - t, **extra})
    print(f'  {key}: {acc(flags)["percent"]:.2f}% ({time.monotonic() - t:.0f}s)', flush=True)
    return flags


def load_images(cfg, limit=LIMIT):
    images, y, paths, manifest = c.load_split(cfg, limit)
    return images.float().div(255), y, paths, manifest


# Randomized smoothing, after Cohen et al., 2019


def cohen_model(sigma):
    """Built and loaded as in the official certify.py. The checkpoint is read as plain tensors."""
    path = WEIGHTS / 'cohen/models/imagenet/resnet50' / f'noise_{sigma:.2f}' / 'checkpoint.pth.tar'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = get_architecture(checkpoint['arch'], 'imagenet')
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval().requires_grad_(False)


def smoothed_predict(clf, x, sigma, n=100, alpha=0.001, batch=400, seed=c.SEED):
    """Official Smooth.predict, image by image. Returns -1 where it abstains."""
    torch.manual_seed(seed)
    smooth = Smooth(clf, CLASSES, sigma)
    return torch.tensor([int(smooth.predict(image.to('cuda'), n, alpha, batch)) for image in x])


def certify(clf, x, y, sigma, n0=100, n=10000, alpha=0.001, batch=400, seed=c.SEED):
    """Official Smooth.certify. Returns the certified L2 radius per image; wrong or abstaining images get -1."""
    torch.manual_seed(seed)
    smooth = Smooth(clf, CLASSES, sigma)
    radii = []
    for image, label in zip(x, y.tolist()):
        guess, radius = smooth.certify(image.to('cuda'), n0, n, alpha, batch)
        radii.append(radius if guess == label else -1.0)
    return torch.tensor(radii)


class Noisy(nn.Module):
    """One noisy forward pass, for attacks that average gradients themselves."""

    def __init__(self, clf, sigma):
        super().__init__()
        self.clf, self.sigma = clf, sigma

    def forward(self, x):
        return self.clf(x + torch.randn_like(x) * self.sigma)


def pgd_eot(clf, x, y, sigma, eps=EPS, steps=50, samples=32, batch=8, seed=c.SEED):
    """PGD on the soft smoothed classifier, as in Salman et al., 2019: cross-entropy of the mean softmax."""
    gen = torch.Generator('cuda').manual_seed(seed)
    out = []
    for xb, yb in zip(x.split(batch), y.split(batch)):
        xb, yb = xb.to('cuda'), yb.to('cuda')
        adv = (xb + (torch.rand(xb.shape, device='cuda', generator=gen) * 2 - 1) * eps).clamp(0, 1)
        for _ in range(steps):
            adv = adv.detach().requires_grad_(True)
            copies = adv.repeat_interleave(samples, 0)
            noise = torch.randn(copies.shape, device='cuda', generator=gen) * sigma
            probs = clf(copies + noise).softmax(1).view(len(xb), samples, -1).mean(1)
            grad = torch.autograd.grad(F.nll_loss(probs.clamp_min(1e-12).log(), yb, reduction='sum'), adv)[0]
            adv = adv.detach() + (eps / 4) * grad.sign()
            adv = torch.min(torch.max(adv, xb - eps), xb + eps).clamp(0, 1)
        out.append(adv.detach().cpu())
    return torch.cat(out)


def certified_table(radii, sigma):
    marks = {f'{r:.2f}': acc(radii >= r) for r in (0.25, 0.5, 1.0)}
    return {'certified_l2': marks, 'correct_and_certified_any_radius': acc(radii >= 0), 'sigma': sigma, 'linf_equivalent_of_radius': {f'{r:.2f}': r / math.sqrt(3 * 224 * 224) for r in (0.25, 0.5, 1.0)}}


def rs(args):
    sigma = args.sigma
    folder = out_dir('rs', f'sigma{sigma:.2f}')
    clf = cohen_model(sigma)
    x, y, _, manifest = load_images(BILINEAR, args.limit)
    c.write_json(folder / 'config.json', {'method': 'randomized smoothing', 'code': COMMITS['locuslab/smoothing'], 'checkpoint': f'Cohen et al. noise_{sigma:.2f}', 'manifest_sha256': manifest, 'images': len(y), 'preprocessing': BILINEAR})

    def score(adv, seed):
        return smoothed_predict(clf, adv, sigma, seed=seed).eq(y)

    clean = step(folder, 'clean_n100', lambda: (score(x, c.SEED), {'n': 100, 'alpha': 0.001}))
    step(folder, 'clean_n1000', lambda: (smoothed_predict(clf, x, sigma, n=1000).eq(y), {'n': 1000, 'alpha': 0.001}))
    step(folder, 'base_noiseless', lambda: (c.predict(clf, x, 64).eq(y), {'note': 'base classifier without noise, one forward pass'}))

    def unaware():
        adv = c.pgd_final(clf, x, y, EPS, 48, 50, EPS / 4)
        c.check_bounds(adv, x, EPS)
        c.save_witnesses(folder / 'unaware_adv.npz', adv)
        return score(adv, c.SEED + 1), {'attack': 'PGD-50 on the base classifier without noise'}
    step(folder, 'unaware_pgd50', unaware)

    def eot():
        adv = pgd_eot(clf, x, y, sigma)
        c.check_bounds(adv, x, EPS)
        c.save_witnesses(folder / 'pgd_eot_adv.npz', adv)
        return score(adv, c.SEED + 2), {'attack': 'PGD-EOT', 'steps': 50, 'samples': 32}
    eot_ok = step(folder, 'aware_pgd_eot', eot)

    def rand():
        aa = AutoAttack(Noisy(clf, sigma), norm='Linf', eps=EPS, version='rand', seed=c.SEED, verbose=False, device='cuda')
        adv = aa.run_standard_evaluation(x, y, bs=args.batch_size).cpu().clamp(0, 1)
        c.check_bounds(adv, x, EPS)
        c.save_witnesses(folder / 'aa_rand_adv.npz', adv)
        return score(adv, c.SEED + 3), {'attack': 'AutoAttack rand: APGD-CE and APGD-DLR with EOT 20'}
    rand_ok = step(folder, 'aware_aa_rand', rand)

    worst = clean & eot_ok & rand_ok
    c.write_json(folder / 'worst_case.json', {'sigma': sigma, 'clean': acc(clean), 'worst_case': acc(worst), 'pgd_eot': acc(eot_ok), 'aa_rand': acc(rand_ok)})
    print(f'  worst case {acc(worst)["percent"]:.2f}%', flush=True)

    if not (folder / 'certify.json').exists():
        t = time.monotonic()
        idx = torch.from_numpy(np.sort(np.random.default_rng(c.SEED).permutation(len(y))[:min(CERTIFY_IMAGES, len(y))]))
        radii = certify(clf, x[idx], y[idx], sigma)
        np.savez_compressed(folder / 'certify_radii.npz', radii=radii.numpy(), index=idx.numpy())
        c.write_json(folder / 'certify.json', {**certified_table(radii, sigma), 'n0': 100, 'n': 10000, 'alpha': 0.001, 'images': len(idx), 'seconds': time.monotonic() - t})
        print(f'  certified at 0.5: {acc(radii >= 0.5)["percent"]:.2f}%', flush=True)


def rs_plain(args):
    """Smoothing around a standard model that was never trained on noise."""
    for name in args.models:
        folder = out_dir('rs_plain', f'{name}_sigma{args.sigma:.2f}')
        clf, cfg, weights = c.load_model(name, 'cuda')
        x, y, _, manifest = load_images(cfg, args.limit)
        c.write_json(folder / 'config.json', {'method': 'randomized smoothing without noise training', 'model': name, 'weights_sha256': weights, 'manifest_sha256': manifest})
        step(folder, 'clean_n100', lambda: (smoothed_predict(clf, x, args.sigma).eq(y), {'n': 100, 'alpha': 0.001}))

        def unaware():
            adv = c.pgd_final(clf, x, y, EPS, 48, 50, EPS / 4)
            return smoothed_predict(clf, adv, args.sigma, seed=c.SEED + 1).eq(y), {'attack': 'PGD-50 on the base classifier without noise'}
        step(folder, 'unaware_pgd50', unaware)


# Feature denoising, ResNet-152 Denoise of Xie et al., 2019, rebuilt from the published TensorFlow definition.


def same_pad(x, kernel, stride):
    """TensorFlow SAME padding, which is asymmetric on even sizes."""
    pads = []
    for size in (x.shape[-1], x.shape[-2]):
        total = max(kernel - stride, 0) if size % stride == 0 else max(kernel - size % stride, 0)
        pads += [total // 2, total - total // 2]
    return F.pad(x, pads)


class Unit(nn.Module):
    def __init__(self, c_in, c_out, kernel, stride=1):
        super().__init__()
        self.kernel, self.stride = kernel, stride
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride, bias=False)
        self.bn = nn.BatchNorm2d(c_out, eps=1e-5)

    def forward(self, x):
        return self.bn(self.conv(same_pad(x, self.kernel, self.stride)))


class Bottleneck(nn.Module):
    def __init__(self, c_in, width, stride):
        super().__init__()
        self.conv1, self.conv2, self.conv3 = Unit(c_in, width, 1), Unit(width, width, 3, stride), Unit(width, width * 4, 1)
        self.convshortcut = Unit(c_in, width * 4, 1, stride) if c_in != width * 4 else None

    def forward(self, x):
        out = self.conv3(F.relu(self.conv2(F.relu(self.conv1(x)))))
        return F.relu(out + (self.convshortcut(x) if self.convshortcut else x))


class Denoise(nn.Module):
    """Non-local block with embeddings and softmax, Feature Denoising Fig. 4 and 5."""

    def __init__(self, channels):
        super().__init__()
        self.embedding_theta = nn.Conv2d(channels, channels // 2, 1, bias=False)
        self.embedding_phi = nn.Conv2d(channels, channels // 2, 1, bias=False)
        self.conv = Unit(channels, channels, 1)

    def forward(self, x):
        n, channels, h, w = x.shape
        theta, phi, g = self.embedding_theta(x).flatten(2), self.embedding_phi(x).flatten(2), x.flatten(2)
        affinity = (theta.transpose(1, 2) @ phi / math.sqrt(channels // 2)).softmax(-1)
        return x + self.conv((affinity @ g.transpose(1, 2)).transpose(1, 2).reshape(n, channels, h, w))


class R152Denoise(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = Unit(3, 64, 7, 2)
        channels = 64
        for i, (count, width, stride) in enumerate(zip((3, 8, 36, 3), (64, 128, 256, 512), (1, 2, 2, 2))):
            blocks = nn.ModuleDict()
            for b in range(count):
                blocks[f'block{b}'] = Bottleneck(channels, width, stride if b == 0 else 1)
                channels = width * 4
            setattr(self, f'group{i}', blocks)
            setattr(self, f'group{i}_denoise', Denoise(channels))
        self.linear = nn.Linear(2048, CLASSES)

    def forward(self, x):
        x = same_pad(F.relu(self.conv0(x)), 3, 2)
        x = F.max_pool2d(x, 3, 2)
        for i in range(4):
            for block in getattr(self, f'group{i}').values():
                x = block(x)
            x = getattr(self, f'group{i}_denoise')(x)
        return self.linear(x.mean((2, 3)))


class BGRClassifier(c.PixelClassifier):
    """Takes [0,1] RGB. The released model reads BGR scaled to [-1,1], as in image_preprocess of adv_model.py."""

    def forward(self, x):
        return self.model(((x - self.mean) / self.std).flip(1))


def load_r152_denoise():
    model = R152Denoise()
    used = set()
    with np.load(WEIGHTS / 'fd/R152-Denoise.npz', allow_pickle=False) as data:
        def take(key):
            used.add(key)
            return torch.from_numpy(data[key].copy())

        for name, module in model.named_modules():
            tf_name = name.replace('.', '/')
            if isinstance(module, Unit):
                module.conv.weight.data.copy_(take(f'{tf_name}/W').permute(3, 2, 0, 1))
                module.bn.weight.data.copy_(take(f'{tf_name}/bn/gamma'))
                module.bn.bias.data.copy_(take(f'{tf_name}/bn/beta'))
                module.bn.running_mean.copy_(take(f'{tf_name}/bn/mean/EMA'))
                module.bn.running_var.copy_(take(f'{tf_name}/bn/variance/EMA'))
            elif isinstance(module, Denoise):
                for part in ('embedding_theta', 'embedding_phi'):
                    getattr(module, part).weight.data.copy_(take(f'{tf_name}/{part}/W').permute(3, 2, 0, 1))
        model.linear.weight.data.copy_(take('linear/W').T)
        model.linear.bias.data.copy_(take('linear/b'))
        left = set(data.keys()) - used
    if left:
        raise ValueError(f'{len(left)} weights were not used, such as {sorted(left)[:5]}')
    return BGRClassifier(model, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)).to('cuda').eval().requires_grad_(False)


def fd_check(args):
    """Is the port right? Clean accuracy on all 50,000 images, and the published targeted attack on the 1,000."""
    folder = out_dir('fd')
    clf = load_r152_denoise()
    flat = c.VAL_DIR
    c.VAL_DIR = c.FULL_VAL
    # 50,000 images fit in memory as bytes, not as floats.
    images, y, _, _ = c.load_split(BICUBIC, args.full_limit)
    step(folder, 'check_clean_full_val', lambda: (torch.cat([c.predict(clf, chunk.float().div(255), args.batch_size) for chunk in images.split(1000)]).eq(y), {'published_clean_error': 34.7, 'images': len(y)}))
    del images
    c.VAL_DIR = flat
    x, y, _, _ = load_images(BICUBIC, args.limit)

    def targeted():
        gen = torch.Generator('cuda').manual_seed(c.SEED)
        eps, out, hits = 16 / 255, [], []
        for xb, yb in zip(x.split(args.batch_size), y.split(args.batch_size)):
            xb, yb = xb.to('cuda'), yb.to('cuda')
            target = (yb + torch.randint(1, CLASSES, yb.shape, device='cuda', generator=gen)) % CLASSES
            adv = (xb + (torch.rand(xb.shape, device='cuda', generator=gen) * 2 - 1) * eps).clamp(0, 1)
            for _ in range(100):
                adv = adv.detach().requires_grad_(True)
                grad = torch.autograd.grad(F.cross_entropy(clf(adv), target, reduction='sum'), adv)[0]
                adv = adv.detach() - (1 / 255) * grad.sign()
                adv = torch.min(torch.max(adv, xb - eps), xb + eps).clamp(0, 1)
            pred = clf(adv.detach()).argmax(1)
            out.append(pred.eq(yb).cpu())
            hits.append(pred.eq(target).cpu())
        return torch.cat(out), {'attack': 'targeted PGD-100, 16/255', 'attack_success': acc(torch.cat(hits)), 'published_error_and_success': [54.5, 26.6]}
    step(folder, 'check_targeted_pgd100', targeted)


def fd(args):
    folder = out_dir('fd')
    clf = load_r152_denoise()
    x, y, _, manifest = load_images(BICUBIC, args.limit)
    c.write_json(folder / 'config.json', {'method': 'feature denoising', 'code': COMMITS['facebookresearch/ImageNet-Adversarial-Training'], 'checkpoint': 'R152-Denoise.npz', 'manifest_sha256': manifest, 'images': len(y), 'preprocessing': BICUBIC})
    step(folder, 'clean', lambda: (c.predict(clf, x, args.batch_size).eq(y), {}))

    def attack():
        aa = AutoAttack(clf, norm='Linf', eps=EPS, version='standard', seed=c.SEED, verbose=False, device='cuda')
        adv = aa.run_standard_evaluation(x, y, bs=args.batch_size).cpu().clamp(0, 1)
        c.check_bounds(adv, x, EPS)
        c.save_witnesses(folder / 'autoattack_adv.npz', adv)
        return c.predict(clf, adv, args.batch_size).eq(y), {'attack': 'standard AutoAttack'}
    step(folder, 'autoattack', attack)


# PatchCleanser, after Xiang et al., 2022


def mask_set(patch=32, per_side=6):
    """Official gen_mask_set, with the 6x6 masks the paper uses."""
    options = Namespace(mask_stride=-1, num_mask=per_side, pa=-1, pb=-1, patch_size=patch)
    return pc_defense.gen_mask_set(options, {'input_size': (3, 224, 224)})[0]


def to_model_scale(clf, x):
    """The official functions take the normalized image and occlude it with 0."""
    return (x.to('cuda') - clf.mean) / clf.std


def passes_needed(table):
    """Forward passes double masking spends on one image, read off its prediction map. Counting only: labels come from the official code."""
    first = np.diag(table)
    values, counts = np.unique(first, return_counts=True)
    passes = len(first)
    if len(values) == 1:
        return passes
    majority = values[np.argsort(counts)][-1]
    for i in np.flatnonzero(first != majority):
        for j in range(len(first)):
            passes += 1
            if table[i, j] != first[i]:
                break
        else:
            return passes
    return passes


@torch.no_grad()
def two_mask_map(clf, x, masks, batch):
    """Predictions for every pair of masks, the same loop as the official pc_certification.py. Returns [images, masks, masks]."""
    count = len(masks)
    out = np.zeros((len(x), count, count), dtype=np.int16)
    zero = torch.tensor(0.).cuda()
    for a in range(count):
        for b in range(a, count):
            mask = torch.logical_and(masks[a], masks[b])
            pred = torch.cat([clf.model(torch.where(mask, to_model_scale(clf, xb), zero)).argmax(1).cpu() for xb in x.split(batch)]).numpy()
            out[:, a, b] = pred
            out[:, b, a] = pred
    return out


@torch.no_grad()
def double_masking(clf, x, masks, batch):
    """Official double_masking, batch by batch."""
    return torch.cat([torch.from_numpy(pc_defense.double_masking(to_model_scale(clf, xb), masks, clf.model)) for xb in x.split(batch)])


class MaskedVotes(nn.Module):
    """Mean log-probability over the first-round masks. Gives an attacker a gradient through the defense."""

    def __init__(self, clf, masks):
        super().__init__()
        self.clf = clf
        self.register_buffer('masks', torch.cat(masks))

    def forward(self, x):
        # Occluding with the mean color on the pixel scale is occluding with 0 on the model scale.
        views = torch.cat([torch.where(m[None], x, self.clf.mean) for m in self.masks])
        return self.clf(views).log_softmax(1).view(len(self.masks), len(x), -1).mean(0)


def load_masked_vit():
    """Official get_model. The checkpoint also stores the training arguments, which are the only non-tensor it may hold."""
    torch.serialization.add_safe_globals([Namespace])
    model = pc_setup.get_model('vit_base_patch16_224_cutout2_128', 'imagenet', str(WEIGHTS / 'patchcleanser'))
    # Same data configuration that the official get_data_loader resolves from the model.
    cfg = timm.data.resolve_data_config({}, model=model)
    return c.PixelClassifier(model, cfg['mean'], cfg['std']).to('cuda').eval().requires_grad_(False), {**BICUBIC, **cfg}


def pc(args):
    masks = mask_set()
    for name in args.models:
        folder = out_dir('pc', name)
        if (folder / 'map_summary.json').exists():
            continue
        t = time.monotonic()
        clf, cfg = load_masked_vit() if name == 'masked_vit' else c.load_model(name, 'cuda')[:2]
        x, y, _, manifest = load_images(cfg, args.limit)
        table = two_mask_map(clf, x, masks, args.batch_size)
        np.savez_compressed(folder / 'two_mask_map.npz', map=table)
        pred = torch.tensor([int(pc_defense.double_masking_precomputed(row)) for row in table])
        passes = [passes_needed(row) for row in table]
        certified = torch.tensor([bool(pc_defense.certify_precomputed(row, label)) for row, label in zip(table, y.tolist())])
        np.savez_compressed(folder / 'flags.npz', clean_ok=pred.eq(y).numpy(), certified=certified.numpy())
        c.write_json(folder / 'map_summary.json', {
            'method': 'PatchCleanser', 'code': COMMITS['inspire-group/PatchCleanser'], 'model': name, 'patch': 32, 'masks': len(masks), 'manifest_sha256': manifest, 'images': len(y),
            'undefended': acc(c.predict(clf, x, 64).eq(y)), 'clean': acc(pred.eq(y)), 'certified_one_patch': acc(certified),
            'passes_mean': statistics.mean(passes), 'passes_median': statistics.median(passes), 'passes_max': max(passes), 'seconds': time.monotonic() - t})
        print(f'  {name}: clean {acc(pred.eq(y))["percent"]:.2f}% certified {acc(certified)["percent"]:.2f}% passes {statistics.mean(passes):.1f} ({time.monotonic() - t:.0f}s)', flush=True)
        if name != 'masked_vit' and (c.OUT_ROOT / 'x02' / name).exists():
            subset = np.sort(np.random.default_rng(c.SEED).permutation(3923)[:args.limit or 3923])

            def unaware(subset=subset):
                adv = torch.from_numpy(np.load(c.OUT_ROOT / 'x02' / name / 'pgd50_eps4_255_adv.npz')['adv'][subset]).float().div(255)
                return double_masking(clf, adv, masks, args.batch_size).eq(y), {'note': 'global Linf budget, outside the threat model of a patch defense'}
            step(folder, 'unaware_pgd50', unaware)


def pc_patchfool(args):
    """DeiT-Base: the X18 witnesses, and a version crafted against the first-round masks."""
    masks = mask_set()
    folder = out_dir('pc', 'deit_base')
    clf, cfg, weights = c.load_model('deit_base', 'cuda')
    x, y, _, manifest = load_images(cfg, None)
    if args.limit:
        x, y = x[:args.limit], y[:args.limit]
    c.write_json(folder / 'patchfool_config.json', {'weights_sha256': weights, 'manifest_sha256': manifest, 'images': len(y)})
    step(folder, 'all_images_clean', lambda: (double_masking(clf, x, masks, 48).eq(y), {}))
    for patches in (1, 2, 4):
        def witnesses(patches=patches):
            adv = torch.from_numpy(np.load(c.OUT_ROOT / 'x18/deit_base' / f'patchfool_{patches}_adv.npz')['adv'][:len(y)]).float().div(255)
            return double_masking(clf, adv, masks, 48).eq(y), {'patches': patches, 'witnesses': 'X18, crafted on the bare classifier'}
        step(folder, f'patchfool_{patches}', witnesses)
    idx = more.subset(Namespace(y=y))
    net = MaskedVotes(clf, masks).to('cuda')
    for patches in (1, 2, 4):
        def aware(patches=patches):
            adv = more.patch_fool(net, clf, x[idx], y[idx], patches, args.aware_batch, steps=100)
            c.save_witnesses(folder / f'patchfool_aware_{patches}_adv.npz', adv)
            return double_masking(clf, adv, masks, 48).eq(y[idx]), {'patches': patches, 'steps': 100, 'attack': 'PatchFool through all 36 first-round masks'}
        step(folder, f'patchfool_aware_{patches}', aware)


# FreqPress on the same 1,000 images


def fp(args):
    """FreqPress on the backbones of the comparators: unaware PGD-50 and AutoAttack, then the full aware protocol at 4/255."""
    args.limit = args.limit or LIMIT
    for name in args.models:
        run = runner.Run('x20_fp', name, args)
        key = 'pgd50_eps4_255'
        if not run.done(key):
            t = time.monotonic()
            run.finish(key, c.pgd_final(run.clf, run.x, run.y, EPS, run.bs, 50, EPS / 4), EPS, t, 'bare', {'steps': 50, 'alpha': EPS / 4})
        key = 'autoattack_eps4_255'
        if not run.done(key):
            t = time.monotonic()
            aa = AutoAttack(run.clf, norm='Linf', eps=EPS, version='standard', seed=c.SEED, verbose=False, device=run.device)
            run.finish(key, aa.run_standard_evaluation(run.x, run.y, bs=run.bs).cpu().clamp(0, 1), EPS, t, 'bare', {'version': 'standard'})
        runner.x04_06(run, {'4_255': EPS})


def fp_subset(args):
    """DeiT-Small and ViT-Base already have per-image flags on all 3,923 images, so read off the same 1,000."""
    folder = out_dir('fp_subset')
    index = np.sort(np.random.default_rng(c.SEED).permutation(3923)[:LIMIT])
    for name in ('deit_small', 'vit_base'):
        def flags(exp, key, field):
            return torch.from_numpy(np.load(c.OUT_ROOT / exp / name / f'{key}_flags.npz')[field][index])
        clean = flags('x01', 'clean', 'clean_ok')
        defended = flags('x01', 'clean', 'defended_ok')
        worst = defended.clone()
        attacks = [f'bpda_{a}_{s}_eps4_255' for a in ('pgd', 'apgd_ce', 'apgd_dlr') for s in ('filter', 'identity')] + ['bpda_square_eps4_255']
        for key in attacks:
            worst &= flags('x04_06', key, 'defended_ok')
        c.write_json(folder / f'{name}.json', {
            'model': name, 'images': LIMIT, 'clean_no_defense': acc(clean), 'clean_defended': acc(defended),
            'unaware_pgd50_defended': acc(flags('x02', 'pgd50_eps4_255', 'defended_ok')), 'unaware_autoattack_defended': acc(flags('x02', 'autoattack_eps4_255', 'defended_ok')),
            'worst_case_aware': acc(worst)})
        print(name, acc(defended)['percent'], acc(worst)['percent'], flush=True)


# Cost on this machine


def timed(fn, device='cuda'):
    if device == 'cuda':
        torch.cuda.synchronize()
    t = time.perf_counter()
    result = fn()
    if device == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1000, result


def gflops(model):
    """Model MACs from fvcore, counted as FLOPs. Fused attention is switched off because fvcore cannot see it."""
    for module in model.modules():
        if hasattr(module, 'fused_attn'):
            module.fused_attn = False
    probe = torch.zeros(1, 3, 224, 224, device=next(model.parameters()).device)
    counter = FlopCountAnalysis(model, probe).unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    return counter.total() / 1e9


def cost(args):
    folder = out_dir('cost')
    torch.set_grad_enabled(False)
    masks = mask_set()
    freqpress = c.PIPELINES['freqpress']
    x, _, _, manifest = load_images(BICUBIC, args.cost_images)
    to_pil = transforms.ToPILImage()
    pictures = [to_pil(t) for t in x]

    def median_ms(calls, device='cuda'):
        return statistics.median(timed(call, device)[0] for call in calls)

    results = {}
    results['freqpress_pipeline_only'] = {'cpu_ms_one_thread': median_ms([lambda p=p: freqpress(p, c.DEFENSE).convert('RGB') for p in pictures], 'cpu')}

    def row(name, clf, per_image, passes, retraining):
        params = sum(p.numel() for p in clf.parameters())
        ms = [timed(lambda xi=xi: per_image(clf, xi.to('cuda'))) for xi in x[:args.cost_images]][5:]
        # The official smoothing and PatchCleanser code is tied to CUDA, so CPU time is measured for one forward pass of the model.
        core = clf[1].module if isinstance(clf, nn.Sequential) else clf.model
        core.cpu()
        torch.set_num_threads(8)
        cpu = [timed(lambda xi=xi: core(xi[None]), 'cpu')[0] for xi in x[:25]][5:]
        core.cuda()
        results[name] = {'gpu_ms': statistics.median(m for m, _ in ms), 'cpu_ms_one_forward_pass_8_threads': statistics.median(cpu), 'forward_passes': passes, 'parameters': params, 'needs_retraining': retraining}
        print(name, results[name], flush=True)

    plain = lambda clf, xi: clf(xi[None])
    for name in ('deit_small', 'vit_base', 'resnet50', 'resnet152', 'deit_base'):
        clf = c.load_model(name, 'cuda')[0]
        results[f'{name}_flops'] = {'gflops': gflops(clf.model)}
        row(name, clf, plain, 1, False)
        del clf
    clf = cohen_model(0.25)
    results['resnet50_noise_flops'] = {'gflops': gflops(clf[1].module)}
    smooth = Smooth(clf, CLASSES, 0.25)
    row('smoothing_n100', clf, lambda m, xi: smooth.predict(xi, 100, 0.001, 100), 100, True)
    row('smoothing_n1000', clf, lambda m, xi: smooth.predict(xi, 1000, 0.001, 400), 1000, True)
    clf = load_r152_denoise()
    results['r152_denoise_flops'] = {'gflops': gflops(clf.model)}
    row('feature_denoising', clf, plain, 1, True)
    del clf
    for name, build, retraining in (('patchcleanser_vit_base_masked', load_masked_vit, True), ('patchcleanser_deit_base_plain', lambda: c.load_model('deit_base', 'cuda')[:2], False), ('patchcleanser_deit_small_plain', lambda: c.load_model('deit_small', 'cuda')[:2], False), ('patchcleanser_vit_base_plain', lambda: c.load_model('vit_base', 'cuda')[:2], False)):
        clf, _ = build()
        row(name, clf, lambda m, xi: double_masking(m, xi[None], masks, 1), 'see the map summaries', retraining)
        del clf
    for name in x14.NEWER:
        clf = x14.load_newer(name, c.ROOT / 'robustbench').to('cuda').eval().requires_grad_(False)
        results[f'{name}_flops'] = {'gflops': gflops(clf.model)}
        row(name, clf, plain, 1, True)
        del clf
    # Pure arithmetic of the filter stage: forward and inverse 2-D complex FFT plus the mask on three channels. WebP has no standard count, so it is left out.
    n = 224 * 224
    results['freqpress_filter_arithmetic_gflops'] = 3 * (2 * 5 * n * math.log2(n) + 2 * n) / 1e9
    c.write_json(folder / 'cost.json', {'images': args.cost_images, 'gpu': torch.cuda.get_device_name(0), 'results': results})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=('rs', 'rs_plain', 'fd', 'fd_check', 'pc', 'pc_patchfool', 'fp', 'fp_subset', 'cost'))
    p.add_argument('--sigma', type=float, default=0.25)
    p.add_argument('--models', nargs='+', default=[])
    p.add_argument('--limit', type=int, default=LIMIT)
    p.add_argument('--full-limit', type=int, default=None, help='Images for the full validation check; smoke tests only')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--aware-batch', type=int, default=4)
    p.add_argument('--cost-images', type=int, default=205)
    args = p.parse_args()
    torch.manual_seed(c.SEED)
    globals()[args.task](args)


if __name__ == '__main__':
    main()
