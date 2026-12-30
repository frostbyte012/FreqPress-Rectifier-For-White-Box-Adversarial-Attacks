"""X21: attack intensity against visibility, in the defense-unaware setting.

As the attack grows stronger, does FreqPress keep working until the perturbation becomes visible?
Two intensity axes, both crafted on the bare classifier and scored through the real pipeline:
  pgd_eps{k}   L-infinity PGD, 10 steps, alpha = eps/4, eps = k/255 for k in PGD_EPS
  cw_k{kappa}  C&W L2 with confidence kappa, c = 100, 1,000 steps (c = 10 cannot reach kappa = 40); success means margin <= -kappa
Each result records accuracy with no defense, FreqPress and JPEG q = 75 (the JPEG of Table 9), the attack success,
and how visible the perturbation is (PSNR, SSIM, LPIPS-Alex, L2, L-infinity), as 5/25/50/75/95 percentiles.
The C&W trace logs the median norm of the best perturbation every 100 steps, which shows convergence.
Example images for the figure are saved in examples_{key}.npz.

    python -m revision_eval.x21 --models deit_small resnet18
"""
import argparse
import time

import lpips
import numpy as np
from skimage.metrics import structural_similarity
import torch
from torch.nn import functional as F

from revision_eval import common as c
from revision_eval import more  # registers the JPEG pipeline
from revision_eval.run import Run, acc

PGD_EPS = (1, 2, 4, 8, 16, 32, 64)
KAPPAS = (0, 5, 10, 15, 20, 30)
N_PGD, N_CW, N_SHOW = 500, 200, 6
CW_CONST, CW_STEPS, CW_LR = 100, 1000, 0.01
JPEG = {'quality': 75}
Q = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])


def quantiles(v):
    v = v[torch.isfinite(v)]
    return v.quantile(Q).tolist() if len(v) else []


class Visibility:
    def __init__(self, device):
        self.device = device
        self.lpips = lpips.LPIPS(net='alex', verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, adv, x, batch_size=50):
        d = (adv - x).flatten(1)
        mse = d.pow(2).mean(1)
        psnr = 10 * torch.log10(1 / mse.clamp_min(1e-12))
        ssim = torch.tensor([structural_similarity(a.permute(1, 2, 0).numpy(), b.permute(1, 2, 0).numpy(), channel_axis=-1, data_range=1.0)
                             for a, b in zip(adv, x)])
        lp = torch.cat([self.lpips(adv[i:i + batch_size].to(self.device) * 2 - 1, x[i:i + batch_size].to(self.device) * 2 - 1).flatten().cpu()
                        for i in range(0, len(x), batch_size)])
        changed = mse > 0
        out = {name: quantiles(v[changed]) for name, v in (('psnr_db', psnr), ('ssim', ssim), ('lpips', lp), ('l2', d.norm(dim=1)), ('linf', d.abs().max(1)[0]))}
        out['changed_images'] = int(changed.sum())
        return out


def cw_kappa(net, x, y, const, kappa, steps, batch_size, lr=CW_LR, every=100):
    """C&W L2 with confidence kappa in tanh space. Keeps the smallest perturbation whose margin is at most -kappa.
    Images never reaching that margin keep their clean input and count as failures."""
    device = next(net.parameters()).device
    best, best_l2 = x.clone(), torch.full((len(x),), float('inf'))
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
            loss = (l2 + const * (margin + kappa).clamp_min(0)).sum()
            opt.zero_grad()
            loss.backward()
            with torch.no_grad():
                hit = (margin <= -kappa).cpu()
                norm = l2.sqrt().cpu()
                better = hit & (norm < best_l2[start:start + batch_size])
                ids = better.nonzero().flatten() + start
                best[ids] = adv[better.to(device)].detach().cpu()
                best_l2[ids] = norm[better]
            opt.step()
            if step % every == 0:
                trace.setdefault(step, []).append(best_l2[start:start + batch_size].clone())
    out = {}
    for step, parts in sorted(trace.items()):
        v = torch.cat(parts)
        found = v[torch.isfinite(v)]
        out[str(step)] = {'found': int(len(found)), 'median_l2_of_best': float(found.median()) if len(found) else None}
    return best, best_l2, out


def evaluate(run, key, adv, x, y, ok, vis, jpeg_net, started, extra, show):
    bare = c.predict(run.clf, adv, 1 if key.startswith('cw') else run.bs).eq(y)
    fp = c.predict(run.defended, adv, run.bs).eq(y)
    jp = c.predict(jpeg_net, adv, run.bs).eq(y)
    result = {'experiment': 'x21', 'model': run.name, 'key': key, 'n': len(x), 'setting': 'defense-unaware, crafted on the bare classifier',
              'clean': acc(ok['bare']), 'freqpress_clean': acc(ok['freqpress']), 'jpeg_clean': acc(ok['jpeg']),
              'after_attack_bare': acc(bare), 'after_attack_freqpress': acc(fp), 'after_attack_jpeg': acc(jp),
              'success_on_clean_correct_pct': (ok['bare'] & ~bare).sum().item() / max(ok['bare'].sum().item(), 1) * 100,
              'visibility': vis(adv, x), 'seconds': time.monotonic() - started, **extra}
    c.write_json(run.out / f'{key}.json', result)
    a = adv[show]
    np.savez_compressed(run.out / f'examples_{key}.npz', adv=(a * 255).round().byte().numpy(),
                        freqpress=(c.apply_pipeline(a).cpu() * 255).round().byte().numpy(), index=show.numpy(),
                        bare_ok=bare[show].numpy(), freqpress_ok=fp[show].numpy())
    v = result['visibility']
    print(f"  {key}: bare {result['after_attack_bare']['percent']:.1f}%  FreqPress {result['after_attack_freqpress']['percent']:.1f}%  "
          f"JPEG {result['after_attack_jpeg']['percent']:.1f}%  median PSNR {v['psnr_db'][2] if v['psnr_db'] else float('nan'):.1f} dB  "
          f"LPIPS {v['lpips'][2] if v['lpips'] else float('nan'):.3f}  ({result['seconds']:.0f}s)", flush=True)


def x21(run, only=None):
    vis = Visibility(run.device)
    jpeg_net = c.Defended(run.clf, 'identity', 'jpeg', JPEG).to(run.device)
    for n, keys in ((N_PGD, [f'pgd_eps{k}' for k in PGD_EPS]), (N_CW, [f'cw_k{k}' for k in KAPPAS])):
        keys = [k for k in keys if not run.done(k) and (not only or k in only)]
        if not keys:
            continue
        idx = more.subset(run, n)
        x, y = run.x[idx], run.y[idx]
        ok = {'bare': c.predict(run.clf, x, run.bs).eq(y), 'freqpress': c.predict(run.defended, x, run.bs).eq(y), 'jpeg': c.predict(jpeg_net, x, run.bs).eq(y)}
        # The same images, correct with and without FreqPress, illustrate every intensity.
        show = (ok['bare'] & ok['freqpress']).nonzero().flatten()[:N_SHOW]
        if not (run.out / f'examples_clean_n{n}.npz').exists():
            np.savez_compressed(run.out / f'examples_clean_n{n}.npz', clean=(x[show] * 255).round().byte().numpy(),
                                freqpress=(c.apply_pipeline(x[show]).cpu() * 255).round().byte().numpy(), index=show.numpy(),
                                paths=np.array([run.paths[i] for i in idx[show]]))
        for key in keys:
            t = time.monotonic()
            if key.startswith('pgd'):
                eps = int(key[len('pgd_eps'):]) / 255
                adv = c.pgd_final(run.clf, x, y, eps, run.bs, 10, eps / 4)
                c.check_bounds(adv, x, eps)
                extra = {'eps': eps, 'eps_255': int(key[len('pgd_eps'):]), 'steps': 10, 'alpha': eps / 4}
            else:
                kappa = int(key[len('cw_k'):])
                adv, l2, trace = cw_kappa(run.clf, x, y, CW_CONST, kappa, CW_STEPS, run.bs)
                found = ok['bare'] & torch.isfinite(l2)
                extra = {'kappa': kappa, 'c': CW_CONST, 'steps': CW_STEPS, 'lr': CW_LR, 'trace': trace,
                         'reached_kappa_on_clean_correct_pct': found.sum().item() / max(ok['bare'].sum().item(), 1) * 100}
            evaluate(run, key, adv, x, y, ok, vis, jpeg_net, t, extra, show)


def show_cw(run, path, kappas=(0, 5, 10, 15, 20)):
    """Figure only: the same C&W on one chosen image, so the C&W row can show the image of the PGD row.
    Adam acts per element and the loss sums over images, so attacking one image alone gives the attack it gets in a batch.
    Accuracies in the figure still come from the 200-image results."""
    i = run.paths.index(path)
    x, y = run.x[i:i + 1], run.y[i:i + 1]
    out = {}
    for kappa in kappas:
        adv, l2, _ = cw_kappa(run.clf, x, y, CW_CONST, kappa, CW_STEPS, 1)
        out[f'k{kappa}'] = (adv[0] * 255).round().byte().numpy()
        out[f'l2_k{kappa}'] = l2.numpy()
        out[f'bare_ok_k{kappa}'] = c.predict(run.clf, adv, 1).eq(y).numpy()
        out[f'freqpress_ok_k{kappa}'] = c.predict(run.defended, adv, 1).eq(y).numpy()
        print(f'  show {path} kappa {kappa}: l2 {l2.item():.2f}  bare_ok {out[f"bare_ok_k{kappa}"][0]}  freqpress_ok {out[f"freqpress_ok_k{kappa}"][0]}', flush=True)
    np.savez_compressed(run.out / 'examples_show_cw.npz', clean=(x[0] * 255).round().byte().numpy(), path=np.array(path), **out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', required=True, choices=c.MODELS)
    p.add_argument('--limit', type=int, default=None, help='Smoke tests only; never for reported results')
    p.add_argument('--batch-size', type=int, default=48)
    p.add_argument('--only', nargs='+', help='Run only these keys, e.g. pgd_eps4 cw_k0')
    p.add_argument('--show-cw', help='Figure only: C&W at every kappa on this one image path, instead of the sweep')
    args = p.parse_args()
    args.eps, args.keys = None, None
    torch.manual_seed(c.SEED)
    for name in args.models:
        run = Run('x21', name, args)
        show_cw(run, args.show_cw) if args.show_cw else x21(run, args.only)


if __name__ == '__main__':
    main()
