"""X13 at smaller budgets: the same defense-aware PGD-50 as X13 (same subset, same surrogates, same crop EOT), at
epsilon = 1/255 and 2/255, for FreqPress and every other input transformation. Results in x13s/{model}/{key}_eps{tag}.json.

    python -m revision_eval.x13s --models deit_small vit_base --eps 1_255 2_255
"""
import argparse
import time

import torch

from revision_eval import common as c
from revision_eval import more
from revision_eval.run import acc


def aware_only(run, key, pipeline, settings, idx, eps, tag):
    out = run.out / f'{key}_eps{tag}.json'
    if out.exists():
        return
    t = time.monotonic()
    net = c.Defended(run.clf, 'identity', pipeline, settings).to(run.device)
    x, y = run.x[idx], run.y[idx]
    clean = c.predict(net, x, run.bs).eq(y)
    aware = clean.clone()
    if pipeline == 'crop':
        adv = more.crop_eot_final(run.clf, x, y, eps, run.bs, 50, eps / 4, settings['ratio'], samples=5)
        c.check_bounds(adv, x, eps)
        aware = c.predict(net, adv, run.bs).eq(y)
    else:
        for surrogate in (('filter', 'identity') if 'filter' in pipeline or pipeline == 'freqpress' else ('identity',)):
            attacker = c.Defended(run.clf, surrogate, pipeline, settings).to(run.device)
            adv = c.pgd_break(attacker, x, y, eps, run.bs, 50, eps / 4, 1)
            c.check_bounds(adv, x, eps)
            aware &= c.predict(net, adv, run.bs).eq(y)
    c.write_json(out, {'experiment': 'x13s', 'model': run.name, 'pipeline': pipeline, 'settings': settings, 'eps': eps,
                       'aware_clean_on_subset': acc(clean), 'aware_pgd50': acc(aware), 'seconds': time.monotonic() - t})
    print(f'  {key} eps{tag}: clean {acc(clean)["percent"]:.2f} aware {acc(aware)["percent"]:.2f} ({time.monotonic() - t:.0f}s)', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', required=True, choices=c.MODELS)
    p.add_argument('--eps', nargs='+', default=['1_255', '2_255'])
    p.add_argument('--batch-size', type=int, default=48)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--keys', nargs='+', default=None)
    args = p.parse_args()
    torch.manual_seed(c.SEED)
    grid = [(f'jpeg_q{q}', 'jpeg', {'quality': q}) for q in (20, 40, 60, 75, 90)]
    grid += [(f'bit_depth_{b}', 'bit_depth', {'bits': b}) for b in (2, 3, 4, 5)]
    grid += [(f'tvm_w{w}', 'tvm', {'weight': w}) for w in (0.03, 0.1)]
    grid += [(f'crop_{r}', 'crop', {'ratio': r}) for r in (0.9, 0.8, 0.7)]
    grid += [('freqpress', 'freqpress', c.DEFENSE)]
    for name in args.models:
        run = more.Run('x13s', name, args)
        idx = more.subset(run)
        for tag in args.eps:
            eps = int(tag.split('_')[0]) / 255
            for key, pipeline, settings in grid:
                aware_only(run, key, pipeline, settings, idx, eps, tag)


if __name__ == '__main__':
    main()
