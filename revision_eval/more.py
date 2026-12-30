"""Remaining revision experiments, on the same protocol as run.py.

    python -m revision_eval.more x10 --models deit_small
"""
import argparse
import io
import time

from autoattack.square import SquareAttack
import numpy as np
from PIL import Image
from skimage.restoration import denoise_tv_chambolle
import timm
import torch
from torch.nn import functional as F

from revision_eval import common as c
from revision_eval.run import Run, acc

SUBSET = 500  # Attacks that are slow per image use this seeded subset; each result records how many images it used.
EPS = 4 / 255


def jpeg(im, d):
    buffer = io.BytesIO()
    im.save(buffer, format='JPEG', quality=d['quality'])
    buffer.seek(0)
    return Image.open(buffer)


def bit_depth(im, d):
    levels = 2 ** d['bits'] - 1
    return Image.fromarray((np.round(np.asarray(im) / 255 * levels) / levels * 255).astype(np.uint8))


def tvm(im, d):
    out = denoise_tv_chambolle(np.asarray(im).astype(float) / 255, weight=d['weight'], channel_axis=-1)
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def random_crop(im, d):
    """Crop and rescale after Guo et al. Each call draws a new crop, so this defense is randomized."""
    w, h = im.size
    size = int(w * d['ratio'])
    rng = np.random.default_rng()
    left, top = rng.integers(0, w - size + 1), rng.integers(0, h - size + 1)
    return im.crop((left, top, left + size, top + size)).resize((w, h), Image.BILINEAR)


c.PIPELINES.update(jpeg=jpeg, bit_depth=bit_depth, tvm=tvm, crop=random_crop)
SURROGATES = {'deit_small': 'resnet152', 'vit_base': 'resnet152', 'resnet18': 'deit_base', 'deit_base': 'resnet152'}


def subset(run, n=SUBSET):
    return torch.from_numpy(np.sort(np.random.default_rng(c.SEED).permutation(len(run.y))[:min(n, len(run.y))]))


def x07(run):
    """EOT over jittered WebP quality. The pipeline is deterministic, so this is only a check."""
    if run.done('eot'):
        return
    t = time.monotonic()
    idx = subset(run)
    x, y = run.x[idx], run.y[idx]
    k, steps = 10, 50
    rng = np.random.default_rng(c.SEED)
    best = x.clone()
    alive = c.predict(run.defended, x, run.bs).eq(y)
    start_alive = alive.clone()
    batch_size = max(run.bs // 4, 4)
    for b in alive.nonzero().flatten().split(batch_size):
        xb, yb = x[b].to(run.device), y[b].to(run.device)
        adv = (xb + (torch.rand_like(xb) * 2 - 1) * EPS).clamp(0, 1)
        keep = torch.arange(len(b), device=run.device)
        for step in range(steps + 1):
            with torch.no_grad():
                wrong = run.defended(adv).argmax(1).ne(yb[keep])
            done = b.to(run.device)[keep[wrong]].cpu()
            best[done], alive[done] = adv[wrong].cpu(), False
            adv, keep = adv[~wrong], keep[~wrong]
            if not len(keep) or step == steps:
                break
            grad = 0
            for q in rng.integers(60, 81, k):
                net = c.Defended(run.clf, 'filter', settings={**c.DEFENSE, 'quality': int(q)})
                grad = grad + c.input_grad(net, adv, yb[keep])
            adv = adv + (EPS / 4) * grad.sign()
            adv = torch.min(torch.max(adv, xb[keep] - EPS), xb[keep] + EPS).clamp(0, 1)
    plain = c.pgd_break(c.Defended(run.clf, 'filter').to(run.device), x, y, EPS, run.bs, steps, EPS / 4, 1)
    c.check_bounds(best, x, EPS)
    eot_ok = c.predict(run.defended, best, run.bs).eq(y)
    plain_ok = c.predict(run.defended, plain, run.bs).eq(y)
    c.write_json(run.out / 'eot.json', {'experiment': 'x07', 'model': run.name, 'eps': EPS, 'steps': steps, 'eot_samples': k, 'quality_range': [60, 80],
                                        'defended_clean': acc(start_alive), 'with_eot': acc(eot_ok), 'without_eot': acc(plain_ok),
                                        'worst_of_both': acc(eot_ok & plain_ok), 'seconds': time.monotonic() - t})
    print('  EOT', acc(eot_ok)['percent'], 'no EOT', acc(plain_ok)['percent'], flush=True)


def first_break(net, x, y, eps, batch_size, steps, alpha):
    """Step at which each image first fails. -1 means it was already wrong, and steps+1 means it survived."""
    device = next(net.parameters()).device
    out = torch.full((len(x),), steps + 1)
    alive = c.predict(net, x, batch_size).eq(y)
    out[~alive] = -1
    gen = torch.Generator(device=device).manual_seed(c.SEED)
    for b in alive.nonzero().flatten().split(batch_size):
        xb, yb = x[b].to(device), y[b].to(device)
        adv = (xb + (torch.rand(xb.shape, device=device, generator=gen) * 2 - 1) * eps).clamp(0, 1)
        keep = torch.arange(len(b), device=device)
        for step in range(steps + 1):
            z = adv.detach().requires_grad_(True)
            logits = net(z)
            wrong = logits.argmax(1).ne(yb[keep])
            out[b.to(device)[keep[wrong]].cpu()] = step
            if wrong.all() or step == steps:
                break
            grad = torch.autograd.grad(F.cross_entropy(logits, yb[keep], reduction='sum'), z)[0]
            adv = adv.detach() + alpha * grad.sign()
            adv = torch.min(torch.max(adv, xb[keep] - eps), xb[keep] + eps).clamp(0, 1)[~wrong]
            keep = keep[~wrong]
    return out


def x08(run):
    """Gradient-masking checks: accuracy against steps and against epsilon, for a real and a bare target."""
    idx = subset(run, 1000)
    x, y = run.x[idx], run.y[idx]
    nets = {'bare': run.clf, 'filter': c.Defended(run.clf, 'filter').to(run.device), 'identity': c.Defended(run.clf, 'identity').to(run.device)}
    if not run.done('steps_curve'):
        marks, curve = [0, 1, 2, 5, 10, 20, 50, 100, 200], {}
        for name, net in nets.items():
            first = first_break(net, x, y, EPS, run.bs, 200, EPS / 4)
            curve[name] = {str(m): 100 * ((first > m).float().mean().item()) for m in marks}
        c.write_json(run.out / 'steps_curve.json', {'experiment': 'x08', 'model': run.name, 'eps': EPS, 'n': len(x), 'accuracy_after_steps': curve})
    if not run.done('eps_curve'):
        curve = {}
        for levels in (1, 2, 4, 8, 16, 32, 64):
            eps = levels / 255
            row = {}
            for name, net in nets.items():
                adv = c.pgd_break(net, x, y, eps, run.bs, 50, eps / 4, 1)
                c.check_bounds(adv, x, eps)
                row[name] = 100 * c.predict(net, adv, run.bs).eq(y).float().mean().item()
            curve[f'{levels}/255'] = row
            print(f'  eps {levels}/255', row, flush=True)
        c.write_json(run.out / 'eps_curve.json', {'experiment': 'x08', 'model': run.name, 'n': len(x), 'accuracy_at_eps': curve})


def lowpass(delta, radius):
    h, w = delta.shape[-2:]
    fy = torch.fft.fftfreq(h, device=delta.device) * h
    fx = torch.fft.fftfreq(w, device=delta.device) * w
    mask = fy[:, None] ** 2 + fx[None, :] ** 2 <= radius ** 2
    return torch.fft.ifft2(torch.fft.fft2(delta) * mask).real


def x09(run):
    """Perturbations restricted to a low-frequency disc, with the filter differentiated on the way back."""
    net = c.Defended(run.clf, 'filter').to(run.device)
    flags = run.defended_ok.clone()
    for radius in (16, 32):
        key = f'lowfreq_r{radius}'
        if not run.done(key):
            t = time.monotonic()
            adv = c.pgd_break(net, run.x, run.y, EPS, run.bs, 50, EPS / 4, 3, project=lambda d, r=radius: lowpass(d, r))
            delta = (adv - run.x).to(run.device)
            leak = []
            for part in delta.split(run.bs):
                energy = part.flatten(1).pow(2).sum(1)
                moved = energy > 0
                if moved.any():
                    leak.append(((part - lowpass(part, radius)).flatten(1).pow(2).sum(1)[moved] / energy[moved]).cpu())
            leak = torch.cat(leak) if leak else torch.zeros(1)
            run.finish(key, adv, EPS, t, 'defended', {'radius': radius, 'steps': 50, 'restarts': 3, 'out_of_band_energy_median': leak.median().item(), 'out_of_band_energy_p95': leak.quantile(0.95).item()})
        flags &= torch.from_numpy(np.load(run.out / f'{key}_flags.npz')['defended_ok'])
    c.write_json(run.out / 'lowfreq_union.json', {'experiment': 'x09', 'model': run.name, 'eps': EPS, 'defended_clean': acc(run.defended_ok), 'worst_case': acc(flags)})


def craft_transfer(surrogate, x, y, eps, batch_size, method, steps=20):
    """Untargeted attack on a surrogate. mi uses momentum 1.0, after Dong et al., CVPR 2018."""
    device = next(surrogate.parameters()).device
    alpha, out = eps / 8, []
    for xb, yb in zip(x.split(batch_size), y.split(batch_size)):
        xb, yb = xb.to(device), yb.to(device)
        adv, momentum = xb.clone(), torch.zeros_like(xb)
        for _ in range(steps):
            grad = c.input_grad(surrogate, adv, yb)
            if method == 'mi':
                momentum = momentum + grad / grad.abs().flatten(1).mean(1)[:, None, None, None].clamp_min(1e-12)
                grad = momentum
            adv = adv + alpha * grad.sign()
            adv = torch.min(torch.max(adv, xb - eps), xb + eps).clamp(0, 1)
        out.append(adv.cpu())
    return torch.cat(out)


TRANSFER_DEFENSES = {'none': None, 'freqpress': ('freqpress', c.DEFENSE), 'webp': ('webp', c.DEFENSE), 'filter': ('filter', c.DEFENSE), 'jpeg': ('jpeg', {'quality': 75})}


def net_for(run, spec):
    return run.clf if spec is None else c.Defended(run.clf, 'identity', spec[0], spec[1]).to(run.device)


def x10(run):
    """Transfer attacks from a different model family. Every defense is scored on the same adversarial images."""
    surrogate, _, _ = c.load_model(SURROGATES[run.name], run.device)
    clean = {name: acc(c.predict(net_for(run, spec), run.x, run.bs).eq(run.y)) for name, spec in TRANSFER_DEFENSES.items()}
    for eps, tag in ((4 / 255, '4_255'), (8 / 255, '8_255')):
        for method in ('pgd', 'mi'):
            key = f'transfer_{method}_eps{tag}'
            if run.done(key):
                continue
            t = time.monotonic()
            adv = craft_transfer(surrogate, run.x, run.y, eps, run.bs, method)
            c.check_bounds(adv, run.x, eps)
            attacked = {name: acc(c.predict(net_for(run, spec), adv, run.bs).eq(run.y)) for name, spec in TRANSFER_DEFENSES.items()}
            c.write_json(run.out / f'{key}.json', {'experiment': 'x10', 'model': run.name, 'surrogate': SURROGATES[run.name], 'method': method, 'steps': 20, 'eps': eps,
                                                   'clean': clean, 'attacked': attacked, 'seconds': time.monotonic() - t})
            print(f'  {key}', {k: round(v['percent'], 2) for k, v in attacked.items()}, flush=True)


def x11(run):
    """Square attack on each defended system, with accuracy against the query budget."""
    idx = subset(run, 300)
    x, y = run.x[idx], run.y[idx]
    for name in ('none', 'freqpress', 'webp', 'jpeg'):
        key = f'square_{name}'
        if run.done(key):
            continue
        t = time.monotonic()
        net = net_for(run, TRANSFER_DEFENSES[name])
        ok = c.predict(net, x, run.bs).eq(y)
        queries = torch.full((len(x),), 10 ** 9)
        queries[~ok] = 0
        square = SquareAttack(net, norm='Linf', n_queries=5000, eps=EPS, seed=c.SEED, device=run.device)
        batch_size = 150
        for b in ok.nonzero().flatten().split(batch_size):
            xb = x[b].to(run.device)
            square.init_hyperparam(xb)
            with torch.no_grad():
                used, adv = square.attack_single_run(xb, y[b].to(run.device))
                fooled = net(adv).argmax(1).ne(y[b].to(run.device)).cpu()
            queries[b[fooled]] = used[fooled].long().cpu()
        curve = {str(q): 100 * (queries > q).float().mean().item() for q in (0, 10, 100, 500, 1000, 2500, 5000)}
        c.write_json(run.out / f'{key}.json', {'experiment': 'x11', 'model': run.name, 'defense': name, 'eps': EPS, 'n': len(x), 'clean': acc(ok), 'accuracy_after_queries': curve, 'seconds': time.monotonic() - t})
        print(f'  {key}', curve, flush=True)


def crop_eot_final(classifier, x, y, eps, batch_size, steps, alpha, ratio, samples):
    """PGD through differentiable random crops, averaged over draws (EOT), returning the last iterate.
    Identity gradients would misalign a crop, so the geometry is differentiated properly here."""
    device = next(classifier.parameters()).device
    out = []

    def crop_grad(adv, yb):
        z = adv.detach().requires_grad_(True)
        theta = torch.zeros(len(z), 2, 3, device=device)
        theta[:, 0, 0] = theta[:, 1, 1] = ratio
        theta[:, :2, 2] = (torch.rand(len(z), 2, device=device) * 2 - 1) * (1 - ratio)
        grid = F.affine_grid(theta, z.shape, align_corners=False)
        loss = F.cross_entropy(classifier(F.grid_sample(z, grid, mode='bilinear', align_corners=False)), yb, reduction='sum')
        return torch.autograd.grad(loss, z)[0]

    for xb, yb in zip(x.split(batch_size), y.split(batch_size)):
        xb, yb = xb.to(device), yb.to(device)
        adv = (xb + (torch.rand_like(xb) * 2 - 1) * eps).clamp(0, 1)
        for _ in range(steps):
            grad = sum(crop_grad(adv, yb) for _ in range(samples))
            adv = adv + alpha * grad.sign()
            adv = torch.min(torch.max(adv, xb - eps), xb + eps).clamp(0, 1)
        out.append(adv.cpu())
    return torch.cat(out)


def evaluate_defense(run, key, pipeline, settings, adv_unaware, adv_transfer, aware_idx):
    """One defense setting under every threat model, on the same images as every other setting."""
    if run.done(key):
        return
    t = time.monotonic()
    net = c.Defended(run.clf, 'identity', pipeline, settings).to(run.device)
    clean_ok = c.predict(net, run.x, run.bs).eq(run.y)
    unaware_ok = c.predict(net, adv_unaware, run.bs).eq(run.y)
    transfer_ok = c.predict(net, adv_transfer, run.bs).eq(run.y)
    x, y = run.x[aware_idx], run.y[aware_idx]
    aware = c.predict(net, x, run.bs).eq(y)
    if pipeline == 'crop':
        # A failure on one random crop may not repeat, so stopping early would misstate this defense.
        adv = crop_eot_final(run.clf, x, y, EPS, run.bs, 50, EPS / 4, settings['ratio'], samples=5)
        c.check_bounds(adv, x, EPS)
        aware = c.predict(net, adv, run.bs).eq(y)
    else:
        for surrogate in (('filter', 'identity') if 'filter' in pipeline or pipeline == 'freqpress' else ('identity',)):
            attacker = c.Defended(run.clf, surrogate, pipeline, settings).to(run.device)
            adv = c.pgd_break(attacker, x, y, EPS, run.bs, 50, EPS / 4, 1)
            c.check_bounds(adv, x, EPS)
            aware &= c.predict(net, adv, run.bs).eq(y)
    c.write_json(run.out / f'{key}.json', {'experiment': run.exp, 'model': run.name, 'pipeline': pipeline, 'settings': settings, 'eps': EPS,
                                           'clean': acc(clean_ok), 'unaware_pgd50': acc(unaware_ok), 'transfer_mi': acc(transfer_ok),
                                           'aware_clean_on_subset': acc(c.predict(net, x, run.bs).eq(y)), 'aware_pgd50': acc(aware), 'seconds': time.monotonic() - t})
    print(f"  {key}: clean {acc(clean_ok)['percent']:.2f} unaware {acc(unaware_ok)['percent']:.2f} transfer {acc(transfer_ok)['percent']:.2f} aware {acc(aware)['percent']:.2f}", flush=True)


def shared_attacks(run):
    unaware = c.pgd_final(run.clf, run.x, run.y, EPS, run.bs, 50, EPS / 4)
    surrogate, _, _ = c.load_model(SURROGATES[run.name], run.device)
    transfer = craft_transfer(surrogate, run.x, run.y, EPS, run.bs, 'mi')
    del surrogate
    return unaware, transfer, subset(run)


def x12(run):
    """Component and order ablations, including the no-defense row, under each threat model."""
    unaware, transfer, idx = shared_attacks(run)
    if not run.done('none'):
        x, y = run.x[idx], run.y[idx]
        adv = c.pgd_break(run.clf, x, y, EPS, run.bs, 50, EPS / 4, 1)
        c.write_json(run.out / 'none.json', {'experiment': 'x12', 'model': run.name, 'pipeline': 'none', 'eps': EPS, 'clean': acc(run.clean_ok),
                                             'unaware_pgd50': acc(c.predict(run.clf, unaware, run.bs).eq(run.y)), 'transfer_mi': acc(c.predict(run.clf, transfer, run.bs).eq(run.y)),
                                             'aware_clean_on_subset': acc(c.predict(run.clf, x, run.bs).eq(y)), 'aware_pgd50': acc(c.predict(run.clf, adv, run.bs).eq(y))})
    for pipeline in ('filter', 'webp', 'freqpress', 'webp_filter'):
        evaluate_defense(run, pipeline, pipeline, c.DEFENSE, unaware, transfer, idx)


def fig9(run):
    """Figure 9: iFGSM on the bare classifier, through each configuration."""
    if run.done('fig9'):
        return
    curve = {}
    for tag, eps in (('0.05', 0.05), ('0.10', 0.10), ('0.15', 0.15), ('0.20', 0.20)):
        adv = c.ifgsm(run.clf, run.x, run.y, eps, run.bs)
        curve[tag] = {'none': acc(c.predict(run.clf, adv, run.bs).eq(run.y))}
        for pipeline in ('filter', 'webp', 'freqpress'):
            curve[tag][pipeline] = acc(c.predict(c.Defended(run.clf, 'identity', pipeline).to(run.device), adv, run.bs).eq(run.y))
        print(' ', tag, {k: round(v['percent'], 2) for k, v in curve[tag].items()}, flush=True)
    clean = {'none': acc(run.clean_ok)}
    for pipeline in ('filter', 'webp', 'freqpress'):
        clean[pipeline] = acc(c.predict(c.Defended(run.clf, 'identity', pipeline).to(run.device), run.x, run.bs).eq(run.y))
    c.write_json(run.out / 'fig9.json', {'experiment': 'fig9', 'model': run.name, 'clean': clean, 'ifgsm': curve})


def x13(run):
    """Other input transformations, on the same images and attacks, across their own settings so that
    defenses can be compared at matched clean-accuracy loss."""
    unaware, transfer, idx = shared_attacks(run)
    grid = [(f'jpeg_q{q}', 'jpeg', {'quality': q}) for q in (20, 40, 60, 75, 90)]
    grid += [(f'bit_depth_{b}', 'bit_depth', {'bits': b}) for b in (2, 3, 4, 5)]
    grid += [(f'tvm_w{w}', 'tvm', {'weight': w}) for w in (0.03, 0.1)]
    grid += [(f'crop_{r}', 'crop', {'ratio': r}) for r in (0.9, 0.8, 0.7)]
    grid += [('freqpress', 'freqpress', c.DEFENSE)]
    for key, pipeline, settings in grid:
        evaluate_defense(run, key, pipeline, settings, unaware, transfer, idx)


def x15(run):
    """Trade-off across FreqPress settings. A sensitivity analysis, not a way of selecting the setting."""
    unaware, transfer, idx = shared_attacks(run)
    for cutoff in (10, 12, 20, 40, 80):
        for quality in (20, 40, 60, 70, 90):
            evaluate_defense(run, f'd{cutoff}_q{quality}', 'freqpress', {'cutoff': cutoff, 'order': 2, 'quality': quality}, unaware, transfer, idx)


def carlini_wagner(net, x, y, const, steps, marks, batch_size, lr=0.01):
    """C&W L2, untargeted, kappa 0, one constant, in tanh space. Keeps the smallest successful perturbation."""
    device = next(net.parameters()).device
    best = x.clone()
    best_l2 = torch.full((len(x),), float('inf'))
    trace = {}
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start + batch_size].to(device), y[start:start + batch_size].to(device)
        w = torch.atanh((xb * 2 - 1).clamp(-1 + 1e-5, 1 - 1e-5)).detach().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)
        for step in range(1, steps + 1):
            adv = (w.tanh() + 1) / 2
            logits = net(adv)
            one_hot = F.one_hot(yb, logits.shape[1]).bool()
            margin = logits[one_hot] - logits.masked_fill(one_hot, -1e9).max(1)[0]
            l2 = (adv - xb).flatten(1).pow(2).sum(1)
            loss = (l2 + const * margin.clamp_min(0)).sum()
            opt.zero_grad()
            loss.backward()
            with torch.no_grad():
                wrong = logits.argmax(1).ne(yb).cpu()
                better = wrong & (l2.sqrt().cpu() < best_l2[start:start + batch_size])
                ids = better.nonzero().flatten() + start
                best[ids] = adv[better.to(device)].detach().cpu()
                best_l2[ids] = l2.sqrt()[better.to(device)].cpu()
            opt.step()
            if step in marks:
                row = trace.setdefault(step, [0.0, 0])
                row[0] += float(loss.detach())
                row[1] += int((best_l2[start:start + batch_size] < float('inf')).sum())
    return best, best_l2, {str(k): {'loss_sum': v[0], 'found_success_so_far': v[1]} for k, v in trace.items()}


def deepfool(net, x, y, batch_size_unused=None, steps=50, overshoot=0.02, classes=10):
    """DeepFool L2 over the top 10 classes, as in the original paper. One image at a time."""
    device = next(net.parameters()).device
    out = x.clone()
    for i in range(len(x)):
        x0 = x[i:i + 1].to(device)
        adv = x0.clone().requires_grad_(True)
        logits = net(adv)
        label = logits.argmax(1).item()
        top = logits.topk(classes, 1).indices[0]
        total = torch.zeros_like(x0)
        for _ in range(steps):
            if logits.argmax(1).item() != label:
                break
            grads = [torch.autograd.grad(logits[0, k], adv, retain_graph=True)[0] for k in top]
            best, step = float('inf'), None
            for k, g in zip(top[1:], grads[1:]):
                w = g - grads[0]
                f = (logits[0, k] - logits[0, top[0]]).item()
                value = abs(f) / w.norm().clamp_min(1e-12).item()
                if value < best:
                    best, step = value, w
            total = total + (best + 1e-4) * step / step.norm().clamp_min(1e-12)
            adv = (x0 + (1 + overshoot) * total).clamp(0, 1).detach().requires_grad_(True)
            logits = net(adv)
        out[i] = adv.detach().cpu()[0]
    return out


def summarize_norms(l2, ok_before):
    found = l2[ok_before & torch.isfinite(l2)]
    if not len(found):
        return {'found': 0}
    q = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])
    return {'found': len(found), 'l2_quantiles_5_25_50_75_95': found.quantile(q).tolist(), 'l2_mean': found.mean().item()}


def x16(run):
    """C&W and DeepFool on ImageNet-Mini, with budget, success rates, norm distributions and clean baselines."""
    idx = subset(run, 200)
    x, y = run.x[idx], run.y[idx]
    clean_ok, def_ok = c.predict(run.clf, x, run.bs).eq(y), c.predict(run.defended, x, run.bs).eq(y)
    for const in (0.1, 1, 10):
        for target, net, ok in (('bare', run.clf, clean_ok), ('defended', c.Defended(run.clf, 'filter').to(run.device), def_ok)):
            key = f'cw_{target}_c{const}'
            if run.done(key):
                continue
            t = time.monotonic()
            steps = 1000 if target == 'bare' else 500
            adv, l2, trace = carlini_wagner(net, x, y, const, steps, {100, 200, 500, 1000}, run.bs)
            # Minimum-norm witnesses sit on the boundary, where batching alone can flip a bare prediction.
            bare_after, def_after = c.predict(run.clf, adv, 1).eq(y), c.predict(run.defended, adv, run.bs).eq(y)
            success = (ok & torch.isfinite(l2)).sum().item() / max(ok.sum().item(), 1) * 100
            c.write_json(run.out / f'{key}.json', {'experiment': 'x16', 'model': run.name, 'target': target, 'c': const, 'steps': steps, 'lr': 0.01, 'kappa': 0, 'n': len(x),
                                                   'clean': acc(clean_ok), 'defended_clean': acc(def_ok), 'success_on_clean_correct_pct': success, 'norms': summarize_norms(l2, ok),
                                                   'after_attack_bare': acc(bare_after), 'after_attack_defended': acc(def_after), 'trace': trace, 'seconds': time.monotonic() - t})
            print(f'  {key}: success {success:.1f}% defended acc {acc(def_after)["percent"]:.1f}%', flush=True)
    if not run.done('deepfool'):
        t = time.monotonic()
        adv = deepfool(run.clf, x, y)
        l2 = (adv - x).flatten(1).norm(dim=1)
        bare_after, def_after = c.predict(run.clf, adv, 1).eq(y), c.predict(run.defended, adv, run.bs).eq(y)
        c.write_json(run.out / 'deepfool.json', {'experiment': 'x16', 'model': run.name, 'target': 'bare', 'steps': 50, 'overshoot': 0.02, 'n': len(x), 'clean': acc(clean_ok), 'defended_clean': acc(def_ok),
                                                 'success_on_clean_correct_pct': (clean_ok & ~bare_after).sum().item() / max(clean_ok.sum().item(), 1) * 100,
                                                 'norms': summarize_norms(l2.where(~bare_after, torch.tensor(float('inf'))), clean_ok), 'after_attack_bare': acc(bare_after), 'after_attack_defended': acc(def_after), 'seconds': time.monotonic() - t})
        print(f'  deepfool: bare {acc(bare_after)["percent"]:.1f}% defended {acc(def_after)["percent"]:.1f}%', flush=True)


def attention_patches(model, xb, num):
    """Most attended patches at block 4, as in attacks/patch_fool.py, averaging over heads and queries."""
    block = model.model.blocks[4].attn
    was, block.fused_attn = block.fused_attn, False
    saved = {}
    hook = block.attn_drop.register_forward_hook(lambda m, i, o: saved.update(a=o.detach()))
    with torch.no_grad():
        model(xb)
    hook.remove()
    block.fused_attn = was
    return saved['a'].mean(1).mean(1)[:, 1:].argsort(descending=True, dim=1)[:, :num]


def patch_fool(net, chooser, x, y, patches, batch_size, steps=250, lr=0.05):
    """CE loss with Adam inside the chosen 16x16 patches, with no bound on those pixels. lr 0.05 on [0,1]
    corresponds to the original 0.22 on the normalized scale. Decay as in the original."""
    device = next(net.parameters()).device
    out = []
    for xb, yb in zip(x.split(batch_size), y.split(batch_size)):
        xb, yb = xb.to(device), yb.to(device)
        mask = torch.zeros(len(xb), 1, 224, 224, device=device)
        for j, ids in enumerate(attention_patches(chooser, xb, patches)):
            for i in ids.tolist():
                r, q = (i // 14) * 16, (i % 14) * 16
                mask[j, :, r:r + 16, q:q + 16] = 1
        delta = torch.rand_like(xb).requires_grad_(True)
        opt = torch.optim.Adam([delta], lr=lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.95)
        for _ in range(steps):
            adv = xb * (1 - mask) + delta.clamp(0, 1) * mask
            loss = -F.cross_entropy(net(adv), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        out.append((xb * (1 - mask) + delta.detach().clamp(0, 1) * mask).cpu())
    return torch.cat(out)


def x18(run):
    """Figure 8: PatchFool on DeiT-Base, crafted on the bare classifier, plus a defense-aware version."""
    for patches in (1, 2, 4):
        key = f'patchfool_{patches}'
        if not run.done(key):
            t = time.monotonic()
            adv = patch_fool(run.clf, run.clf, run.x, run.y, patches, run.bs)
            np.savez_compressed(run.out / f'{key}_adv.npz', adv=(adv * 255).byte().numpy())
            c.write_json(run.out / f'{key}.json', {'experiment': 'x18', 'model': run.name, 'patches': patches, 'steps': 250, 'clean': acc(run.clean_ok), 'defended_clean': acc(run.defended_ok),
                                                   'attacked_bare': acc(c.predict(run.clf, adv, run.bs).eq(run.y)), 'attacked_defended': acc(c.predict(run.defended, adv, run.bs).eq(run.y)), 'seconds': time.monotonic() - t})
        key = f'patchfool_aware_{patches}'
        if not run.done(key):
            t = time.monotonic()
            idx = subset(run)
            x, y = run.x[idx], run.y[idx]
            adv = patch_fool(c.Defended(run.clf, 'filter').to(run.device), run.clf, x, y, patches, run.bs, steps=100)
            c.write_json(run.out / f'{key}.json', {'experiment': 'x18', 'model': run.name, 'patches': patches, 'steps': 100, 'surrogate': 'filter', 'defended_clean': acc(c.predict(run.defended, x, run.bs).eq(y)),
                                                   'attacked_defended': acc(c.predict(run.defended, adv, run.bs).eq(y)), 'seconds': time.monotonic() - t})
        print(f'  patches {patches} done', flush=True)


EXPERIMENTS = dict(x07=x07, x08=x08, x09=x09, x10=x10, x11=x11, x12=x12, fig9=fig9, x13=x13, x15=x15, x16=x16, x18=x18)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment', choices=EXPERIMENTS)
    p.add_argument('--models', nargs='+', required=True, choices=c.MODELS)
    p.add_argument('--limit', type=int, default=None, help='Seeded subset for smoke tests; never for reported results')
    p.add_argument('--batch-size', type=int, default=48)
    args = p.parse_args()
    torch.manual_seed(c.SEED)
    for name in args.models:
        EXPERIMENTS[args.experiment](Run(args.experiment, name, args))


if __name__ == '__main__':
    main()
