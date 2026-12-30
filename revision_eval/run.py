"""Runner for the revision experiments. Each finished result is one JSON file, and finished files are
skipped, so a stopped job can simply be started again.

    python -m revision_eval.run x01 --models deit_small deit_base --limit 32
"""
import argparse
import math
import time

from autoattack import AutoAttack
from autoattack.autopgd_base import APGDAttack
from autoattack.square import SquareAttack
import numpy as np
import torch

from revision_eval import common as c

EPS_MAIN = {'4_255': 4 / 255, '0.05': 0.05, '0.10': 0.10, '0.15': 0.15}
EPS_T2 = {'0.05': 0.05, '0.10': 0.10, '0.15': 0.15, '0.20': 0.20}


def wilson(k, n):
    """95% Wilson interval, in percent, because ImageNet-Mini has only about 4 images per class."""
    if n == 0:
        return [0.0, 0.0]
    z, p = 1.96, k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (mid - half), 100 * (mid + half)]


def acc(flags):
    k, n = int(flags.sum()), len(flags)
    return {'percent': 100 * k / n, 'correct': k, 'n': n, 'ci95': wilson(k, n)}


class Run:
    def __init__(self, exp, name, args):
        self.exp, self.name, self.args = exp, name, args
        self.device = 'cuda'
        self.out = c.OUT_ROOT / exp / name
        self.out.mkdir(parents=True, exist_ok=True)
        self.clf, self.cfg, weights = c.load_model(name, self.device)
        images, self.y, self.paths, manifest = c.load_split(self.cfg, args.limit)
        self.x = images.float().div(255)
        self.bs = args.batch_size
        args.eps, args.keys = getattr(args, "eps", None), getattr(args, "keys", None)  # more.py and x20 have no --eps or --keys
        eps, keys = args.eps, args.keys
        tag = '' if not (eps or keys) else '_eps' + '-'.join(eps or ['default']) + '_' + '-'.join(keys or ['all'])
        c.write_json(self.out / f'config{tag}.json', c.provenance(name, self.cfg, weights, manifest, {'experiment': exp, 'limit': args.limit, 'batch_size': self.bs, 'eps': eps, 'keys': keys}))
        self.defended = c.Defended(self.clf, 'filter').to(self.device)
        self.clean_ok = c.predict(self.clf, self.x, self.bs).eq(self.y)
        self.defended_ok = c.predict(self.defended, self.x, self.bs).eq(self.y)
        print(f'{exp} {name}: {len(self.y)} images, clean {100 * self.clean_ok.float().mean():.2f}%, defended {100 * self.defended_ok.float().mean():.2f}%', flush=True)

    def done(self, key):
        return (self.out / f'{key}.json').exists()

    def finish(self, key, adv, eps, started, target, extra=None):
        """Re-evaluate witnesses through the real models, check them, and write the result."""
        norms = c.check_bounds(adv, self.x, eps)
        bare_ok = c.predict(self.clf, adv, self.bs).eq(self.y)
        def_ok = c.predict(self.defended, adv, self.bs).eq(self.y)
        np.savez_compressed(self.out / f'{key}_flags.npz', bare_ok=bare_ok.numpy(), defended_ok=def_ok.numpy())
        c.save_witnesses(self.out / f'{key}_adv.npz', adv)
        target_ok = {'bare': bare_ok, 'defended': def_ok}[target]
        start_ok = {'bare': self.clean_ok, 'defended': self.defended_ok}[target]
        success = (start_ok & ~target_ok).sum().item() / max(start_ok.sum().item(), 1) * 100
        result = {'experiment': self.exp, 'model': self.name, 'key': key, 'eps': eps, 'target': target,
                  'clean': acc(self.clean_ok), 'defended_clean': acc(self.defended_ok),
                  'attacked_bare': acc(bare_ok), 'attacked_defended': acc(def_ok),
                  'success_on_target_clean_correct_pct': success, 'max_linf': norms.max().item(),
                  'seconds': time.monotonic() - started, **(extra or {})}
        c.write_json(self.out / f'{key}.json', result)
        print(f"  {key}: bare {result['attacked_bare']['percent']:.2f}%  defended {result['attacked_defended']['percent']:.2f}%  ({result['seconds']:.0f}s)", flush=True)


def x01(run):
    c.write_json(run.out / 'clean.json', {'experiment': 'x01', 'model': run.name, 'clean': acc(run.clean_ok), 'defended_clean': acc(run.defended_ok),
                                          'drop_points': 100 * (run.clean_ok.float().mean() - run.defended_ok.float().mean()).item(),
                                          'paths_sha_order': 'sorted', 'images': len(run.y)})
    np.savez_compressed(run.out / 'clean_flags.npz', clean_ok=run.clean_ok.numpy(), defended_ok=run.defended_ok.numpy())


def x03(run):
    """Table 2: FGSM and iFGSM crafted on the bare classifier, then passed through FreqPress."""
    for tag, eps in EPS_T2.items():
        for attack, fn in (('fgsm', c.fgsm), ('ifgsm', c.ifgsm)):
            key = f'{attack}_eps{tag}'
            if not run.done(key):
                t = time.monotonic()
                run.finish(key, fn(run.clf, run.x, run.y, eps, run.bs), eps, t, 'bare')


def x02(run, eps_map=None):
    """Table 4: defense-unaware PGD, APGD and AutoAttack. All are crafted on the bare classifier."""
    for tag, eps in (eps_map or EPS_MAIN).items():
        for steps in (10, 50):
            key = f'pgd{steps}_eps{tag}'
            if not run.done(key):
                t = time.monotonic()
                run.finish(key, c.pgd_final(run.clf, run.x, run.y, eps, run.bs, steps, eps / 4), eps, t, 'bare', {'steps': steps, 'alpha': eps / 4})
        key = f'apgd_ce_eps{tag}'
        if not run.done(key):
            t = time.monotonic()
            apgd = APGDAttack(run.clf, n_iter=100, norm='Linf', n_restarts=1, eps=eps, seed=c.SEED, loss='ce', device=run.device)
            adv = torch.cat([apgd.perturb(run.x[i:i + run.bs].to(run.device), run.y[i:i + run.bs].to(run.device)).detach().cpu() for i in range(0, len(run.y), run.bs)])
            run.finish(key, adv, eps, t, 'bare', {'steps': 100, 'restarts': 1})
        key = f'autoattack_eps{tag}'
        if not run.done(key):
            t = time.monotonic()
            aa = AutoAttack(run.clf, norm='Linf', eps=eps, version='standard', seed=c.SEED, verbose=False, device=run.device)
            run.finish(key, aa.run_standard_evaluation(run.x, run.y, bs=run.bs).cpu().clamp(0, 1), eps, t, 'bare', {'version': 'standard'})


def apgd_bpda(run, net, eps, loss):
    apgd = APGDAttack(net, n_iter=100, norm='Linf', n_restarts=3, eps=eps, seed=c.SEED, loss=loss, device=run.device)
    # Only images the real pipeline still classifies correctly can be attacked.
    start = c.predict(net, run.x, run.bs).eq(run.y)
    idx = start.nonzero().flatten()
    adv = run.x.clone()
    for i in range(0, len(idx), run.bs):
        batch = idx[i:i + run.bs]
        adv[batch] = apgd.perturb(run.x[batch].to(run.device), run.y[batch].to(run.device)).detach().cpu()
    return adv


def wanted(run, key, tag):
    """With --keys, run only the named attacks, e.g. apgd_ce_filter, so one budget can be split across processes."""
    return not run.args.keys or key.removeprefix('bpda_').removesuffix(f'_eps{tag}') in run.args.keys


def x04_06(run, eps_map=None):
    """Defense-aware: BPDA-PGD (X04), BPDA-APGD (X05), Square, and the per-image worst case (X06)."""
    for tag, eps in (eps_map or {'4_255': 4 / 255, '0.05': 0.05}).items():
        keys = []
        for surrogate in ('filter', 'identity'):
            net = c.Defended(run.clf, surrogate).to(run.device)
            key = f'bpda_pgd_{surrogate}_eps{tag}'
            keys.append(key)
            if not run.done(key) and wanted(run, key, tag):
                t = time.monotonic()
                adv = c.pgd_break(net, run.x, run.y, eps, run.bs, steps=50, alpha=eps / 4, restarts=3)
                run.finish(key, adv, eps, t, 'defended', {'steps': 50, 'restarts': 3, 'alpha': eps / 4, 'surrogate': surrogate})
            for loss in ('ce', 'dlr'):
                key = f'bpda_apgd_{loss}_{surrogate}_eps{tag}'
                keys.append(key)
                if not run.done(key) and wanted(run, key, tag):
                    t = time.monotonic()
                    run.finish(key, apgd_bpda(run, net, eps, loss), eps, t, 'defended', {'steps': 100, 'restarts': 3, 'loss': loss, 'surrogate': surrogate})
        if run.args.keys and 'square' not in run.args.keys:
            continue  # this process runs gradient attacks only; a later job without --keys, or with square, finishes
        # Square needs no gradients. It runs on what survived every gradient attack, as AutoAttack would.
        survivors = run.defended_ok.clone()
        for key in keys:
            survivors &= torch.from_numpy(np.load(run.out / f'{key}_flags.npz')['defended_ok'])
        key = f'bpda_square_eps{tag}'
        keys.append(key)
        if not run.done(key):
            t = time.monotonic()
            adv = run.x.clone()
            idx = survivors.nonzero().flatten()
            square = SquareAttack(run.defended, norm='Linf', n_queries=5000, eps=eps, n_restarts=1, seed=c.SEED, device=run.device, verbose=False)
            for i in range(0, len(idx), run.bs):
                batch = idx[i:i + run.bs]
                adv[batch] = square.perturb(run.x[batch].to(run.device), run.y[batch].to(run.device)).detach().cpu()
            run.finish(key, adv, eps, t, 'defended', {'n_queries': 5000, 'images_attacked': len(idx)})
        worst = run.defended_ok.clone()
        per_attack = {}
        for key in keys:
            flags = torch.from_numpy(np.load(run.out / f'{key}_flags.npz')['defended_ok'])
            per_attack[key] = acc(flags)
            worst &= flags
        c.write_json(run.out / f'worst_case_eps{tag}.json', {'experiment': 'x04_x06', 'model': run.name, 'eps': eps, 'clean': acc(run.clean_ok), 'defended_clean': acc(run.defended_ok),
                                                              'worst_case_defended': acc(worst), 'per_attack': per_attack})
        print(f"  worst case eps{tag}: {100 * worst.float().mean():.2f}%", flush=True)


EXPERIMENTS = {'x01': x01, 'x02': x02, 'x03': x03, 'x04_06': x04_06}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment', choices=EXPERIMENTS)
    p.add_argument('--models', nargs='+', required=True, choices=c.MODELS)
    p.add_argument('--limit', type=int, default=None, help='Seeded subset for smoke tests; never for reported results')
    p.add_argument('--batch-size', type=int, default=48)
    p.add_argument('--keys', nargs='+', help='x04_06 only: attacks to run, from pgd_filter, apgd_ce_filter, apgd_dlr_filter, pgd_identity, apgd_ce_identity, apgd_dlr_identity, square')
    p.add_argument('--eps', nargs='+', help='x02 and x04_06 only: budgets as tags, e.g. 1_255 2_255 (k/255) or 0.05')
    args = p.parse_args()
    torch.manual_seed(c.SEED)
    for name in args.models:
        extra = {}
        if args.eps:
            if args.experiment not in ('x02', 'x04_06'):
                raise SystemExit('--eps applies to x02 and x04_06 only')
            extra['eps_map'] = {t: (int(t.split('_')[0]) / 255 if t.endswith('_255') else float(t)) for t in args.eps}
        EXPERIMENTS[args.experiment](Run(args.experiment, name, args), **extra)


if __name__ == '__main__':
    main()
