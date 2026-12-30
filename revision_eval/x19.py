"""X19: the submitted result rows re-run on the full ImageNet validation set (50,000 images).

Images are attacked in chunks and each chunk is saved, so a stopped job resumes without losing work. Adversarial
images are not kept: 50,000 per attack would take about 6 GB each, and the flags are enough to recompute accuracy.

    python -m revision_eval.x19 --model deit_small --jobs clean pgd10:0.05 autoattack:4_255
    python -m revision_eval.x19 --model deit_base --chunks 1 --jobs patchfool:1

The validation files are in random class order, so --chunks gives a random sample for attacks too slow for all images.
"""
import argparse
import time

from autoattack import AutoAttack
from autoattack.autopgd_base import APGDAttack
import numpy as np
import torch

from revision_eval import common as c
from revision_eval.more import patch_fool
from revision_eval.run import EPS_MAIN, EPS_T2, acc

EPS = {**EPS_MAIN, **EPS_T2}
CHUNK = 4000
STAGES = ('filter', 'webp')


def save(path, **arrays):
    """Write through a temporary file, so a stop or a second queue never leaves a partial chunk."""
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def craft(attack, net, x, y, eps, bs, seed):
    if attack == 'fgsm':
        return c.fgsm(net, x, y, eps, bs)
    if attack == 'ifgsm':
        return c.ifgsm(net, x, y, eps, bs)
    if attack == 'pgd10':
        return c.pgd_final(net, x, y, eps, bs, 10, eps / 4, seed)
    if attack == 'pgd10sub':
        # The step size of the authors' AdvanceAttack/pgd.py, to separate its effect from the other protocol changes.
        return c.pgd_final(net, x, y, eps, bs, 10, min(2 / 255, eps / 10), seed)
    if attack == 'pgd50':
        return c.pgd_final(net, x, y, eps, bs, 50, eps / 4, seed)
    if attack == 'apgd_ce':
        apgd = APGDAttack(net, n_iter=100, norm='Linf', n_restarts=1, eps=eps, seed=seed, loss='ce', device='cuda')
        return torch.cat([apgd.perturb(x[i:i + bs].to('cuda'), y[i:i + bs].to('cuda')).detach().cpu() for i in range(0, len(x), bs)])
    if attack == 'autoattack':
        aa = AutoAttack(net, norm='Linf', eps=eps, version='standard', seed=seed, verbose=False, device='cuda')
        return aa.run_standard_evaluation(x, y, bs=bs).cpu().clamp(0, 1)
    if attack == 'bpda_pgd_filter':
        return c.pgd_break(net, x, y, eps, bs, steps=50, alpha=eps / 4, restarts=3, seed=seed)
    if attack == 'patchfool':
        return patch_fool(net, net, x, y, eps, bs)
    raise ValueError(attack)


def chunks(n):
    return [(i, start, min(start + CHUNK, n)) for i, start in enumerate(range(0, n, CHUNK))]


def clean_flags(out, clf, defended, images, y, bs):
    """Clean accuracy with and without FreqPress, saved chunk by chunk."""
    path = out / 'clean_flags.npz'
    if not path.exists():
        parts = []
        for i, a, b in chunks(len(y)):
            part = out / 'parts' / f'clean_{i}.npz'
            if not part.exists():
                x = images[a:b].float().div(255)
                save(part, clean_ok=c.predict(clf, x, bs).eq(y[a:b]).numpy(), defended_ok=c.predict(defended, x, bs).eq(y[a:b]).numpy())
            parts.append(np.load(part))
        save(path, clean_ok=np.concatenate([p['clean_ok'] for p in parts]), defended_ok=np.concatenate([p['defended_ok'] for p in parts]))
    flags = np.load(path)
    return torch.from_numpy(flags['clean_ok']), torch.from_numpy(flags['defended_ok'])


def stage_nets(clf):
    return {p: c.Defended(clf, 'identity', p).to('cuda') for p in STAGES}


def stages(out, clf, images, y, bs):
    """Figure 9, no attack: each stage alone on clean images."""
    parts = []
    for i, a, b in chunks(len(y)):
        part = out / 'parts' / f'stages_{i}.npz'
        if not part.exists():
            x = images[a:b].float().div(255)
            save(part, **{p: c.predict(net, x, bs).eq(y[a:b]).numpy() for p, net in stage_nets(clf).items()})
        parts.append(np.load(part))
    c.write_json(out / 'stages.json', {'experiment': 'x19', 'clean': {p: acc(torch.from_numpy(np.concatenate([q[p] for q in parts]))) for p in STAGES}})


def run_job(out, name, clf, defended, images, y, bs, attack, tag, clean_ok, defended_ok, max_chunks=None):
    patches = attack == 'patchfool'
    key = f'patchfool_{tag}' if patches else f'{attack}_eps{tag}'
    if (out / f'{key}.json').exists():
        return
    eps, started = int(tag) if patches else EPS[tag], time.monotonic()
    net = defended if attack == 'bpda_pgd_filter' else clf
    # Figure 9 uses the same iFGSM images as Table 2, passed through each stage.
    each_stage = attack == 'ifgsm' and name == 'deit_base'
    selected = chunks(len(y))[:max_chunks]
    n = selected[-1][2]
    parts = []
    for i, a, b in selected:
        part = out / 'parts' / f'{key}_{i}.npz'
        if not part.exists():
            x = images[a:b].float().div(255)
            adv = craft(attack, net, x, y[a:b], eps, bs, c.SEED + i)
            if not patches:
                c.check_bounds(adv, x, eps)
            extra = {p: c.predict(s, adv, bs).eq(y[a:b]).numpy() for p, s in stage_nets(clf).items()} if each_stage else {}
            save(part, bare_ok=c.predict(clf, adv, bs).eq(y[a:b]).numpy(), defended_ok=c.predict(defended, adv, bs).eq(y[a:b]).numpy(), **extra)
            print(f'  {key} chunk {i + 1}/{len(selected)} ({time.monotonic() - started:.0f}s)', flush=True)
        parts.append(np.load(part))
    bare, safe = (torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in ('bare_ok', 'defended_ok'))
    each = {p: acc(torch.from_numpy(np.concatenate([q[p] for q in parts]))) for p in STAGES} if each_stage else {}
    c.write_json(out / f'{key}.json', {'experiment': 'x19', 'model': name, 'key': key, 'eps': None if patches else eps, 'patches': eps if patches else None, 'target': 'defended' if net is defended else 'bare', 'images': n,
                                       'clean': acc(clean_ok[:n]), 'defended_clean': acc(defended_ok[:n]), 'attacked_bare': acc(bare), 'attacked_defended': acc(safe), 'stages': each, 'chunk_size': CHUNK, 'seconds': time.monotonic() - started})
    print(f'  {key}: bare {acc(bare)["percent"]:.2f}%  defended {acc(safe)["percent"]:.2f}%  ({time.monotonic() - started:.0f}s)', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, choices=c.MODELS)
    p.add_argument('--jobs', nargs='+', required=True, help='clean, or attack:eps such as pgd10:0.05')
    p.add_argument('--limit', type=int, default=None, help='Seeded subset for smoke tests; never for reported results')
    p.add_argument('--chunks', type=int, default=None, help='Attack only this many chunks; recorded in the result')
    p.add_argument('--batch-size', type=int, default=48)
    args = p.parse_args()
    torch.manual_seed(c.SEED)
    clf, cfg, weights = c.load_model(args.model, 'cuda')
    images, y, _, manifest = c.load_split(cfg, args.limit)
    out = c.OUT_ROOT / 'x19' / args.model
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    c.write_json(out / 'config.json', c.provenance(args.model, cfg, weights, manifest, {'experiment': 'x19', 'limit': args.limit, 'batch_size': args.batch_size, 'images': len(y)}))
    defended = c.Defended(clf, 'filter').to('cuda')
    clean_ok, defended_ok = clean_flags(out, clf, defended, images, y, args.batch_size)
    c.write_json(out / 'clean.json', {'experiment': 'x19', 'model': args.model, 'clean': acc(clean_ok), 'defended_clean': acc(defended_ok), 'images': len(y)})
    print(f'x19 {args.model}: {len(y)} images, clean {acc(clean_ok)["percent"]:.2f}%, defended {acc(defended_ok)["percent"]:.2f}%', flush=True)
    for job in args.jobs:
        if job == 'stages':
            stages(out, clf, images, y, args.batch_size)
        elif job != 'clean':
            attack, tag = job.split(':')
            run_job(out, args.model, clf, defended, images, y, args.batch_size, attack, tag, clean_ok, defended_ok, args.chunks)


if __name__ == '__main__':
    main()
