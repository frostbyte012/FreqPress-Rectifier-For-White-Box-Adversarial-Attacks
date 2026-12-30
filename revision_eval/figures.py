"""Draw manuscript figures from the saved result JSONs.

    python -m revision_eval.figures fig9 OUTPUT.pdf
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from revision_eval import common as c

# Distinct markers and dashes keep the lines apart in grayscale print, not just by hue.
SERIES = {'freqpress': ('FreqPress', '#2a78d6', 'o', '-'), 'filter': ('Filter only', '#eb6834', 's', '--'), 'webp': ('WebP only', '#1baf7a', '^', '-.'), 'none': ('No Defense', '#eda100', 'D', ':')}


def fig9(out):
    d = json.loads((c.OUT_ROOT / 'fig9' / 'deit_base' / 'fig9.json').read_text())
    keys = sorted(d['ifgsm'], key=float)
    xs = [0.0] + [float(k) for k in keys]
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for name, (label, color, marker, dash) in SERIES.items():
        ys = [d['clean'][name]['percent']] + [d['ifgsm'][k][name]['percent'] for k in keys]
        ax.plot(xs, ys, color=color, marker=marker, linestyle=dash, linewidth=1.5, markersize=4.5, label=label, clip_on=False, zorder=3)
    ax.set_xlabel(r'iFGSM perturbation bound $\epsilon$')
    ax.set_ylabel('Accuracy (%)')
    ax.set_xticks(xs)
    ax.set_xticklabels(['Clean'] + [f'{x:g}' for x in xs[1:]])
    ax.set_xlim(0, xs[-1])
    ax.set_ylim(0, 100)
    ax.grid(axis='y', color='#e4e3df', linewidth=0.6, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper right', fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)


def tradeoff(out):
    """Clean accuracy against defense-unaware accuracy on DeiT-Small, for every setting that was run."""
    def load(exp, name):
        d = json.loads((c.OUT_ROOT / exp / 'deit_small' / f'{name}.json').read_text())
        return d['clean']['percent'], d['unaware_pgd50']['percent']

    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    sweep = [load('x15', f'd{d}_q{q}') for d in (10, 12, 20, 40, 80) for q in (20, 40, 60, 70, 90)]
    ax.scatter(*zip(*sweep), color='#2a78d6', marker='o', s=16, label='FreqPress', zorder=3)
    for label, color, marker, names in (('JPEG', '#eb6834', 's', [f'jpeg_q{q}' for q in (20, 40, 60, 75, 90)]), ('Bit depth', '#1baf7a', '^', [f'bit_depth_{b}' for b in (2, 3, 4, 5)]), ('TVM', '#eda100', 'D', ['tvm_w0.1', 'tvm_w0.03'])):
        ax.plot(*zip(*[load('x13', n) for n in names]), color=color, marker=marker, markersize=4, linewidth=1.2, linestyle='--', label=label, zorder=3)
    ax.scatter(*load('x13', 'crop_0.9'), color='#e87ba4', marker='P', s=36, label='Random crop', zorder=4)
    ax.scatter(*load('x15', 'd40_q70'), facecolor='none', edgecolor='#0b0b0b', marker='o', s=70, linewidth=1, zorder=5)
    x, y = load('x15', 'd40_q70')
    ax.annotate(r'$D_0=40$, $q=70$', (x, y), xytext=(-46, 6), textcoords='offset points', fontsize=7, ha='center')
    ax.set_xlabel('Clean accuracy (%)')
    ax.set_ylabel('Defense-unaware accuracy (%)')
    ax.set_xlim(25, 82)
    ax.set_ylim(0, 70)
    ax.grid(color='#e4e3df', linewidth=0.6, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='upper center', ncol=5, fontsize=6.2, columnspacing=0.7, handlelength=1.4, handletextpad=0.3, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
    fig.savefig(out)


def intensity(out, model='deit_small', example=0):
    """X21: the same image under PGD of rising epsilon and C&W of rising kappa, two rows of six equal square panels in one column.
    Below each panel are the median PSNR and the FreqPress accuracy over all attacked images of that level
    (500 for PGD, 200 for C&W), not only the image shown. The C&W images come from show_cw on this image."""
    import numpy as np
    root = c.OUT_ROOT / 'x21' / model
    show = np.load(root / 'examples_show_cw.npz')
    clean = np.load(root / 'examples_clean_n500.npz')
    assert str(show['path']) == str(clean['paths'][example])
    rows = (('PGD', [('Clean', None, clean['clean'][example], 'pgd_eps4')]
             + [(f'{k}/255', f'pgd_eps{k}', np.load(root / f'examples_pgd_eps{k}.npz')['adv'][example], None) for k in (4, 8, 16, 32, 64)]),
            ('C&W', [('Clean', None, show['clean'], 'cw_k0')]
             + [(rf'$\kappa={k}$', f'cw_k{k}', show[f'k{k}'], None) for k in (0, 5, 10, 15, 20)]))
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 5.5, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 6, figsize=(3.45, 1.84))
    for r, (name, cols) in enumerate(rows):
        for j, (title, key, img, clean_key) in enumerate(cols):
            ax = axes[r, j]
            if key is None:
                d = json.loads((root / f'{clean_key}.json').read_text())
                note = f"\n{d['freqpress_clean']['percent']:.1f}%"
            else:
                d = json.loads((root / f'{key}.json').read_text())
                note = f"{d['visibility']['psnr_db'][2]:.1f} dB\n{d['after_attack_freqpress']['percent']:.1f}%"
            ax.imshow(img.transpose(1, 2, 0))
            ax.set_title(title, pad=1.5)
            ax.set_xlabel(note, labelpad=1.5, linespacing=1.05)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(name, labelpad=1.5, fontweight='bold')
            for s in ax.spines.values():
                s.set_linewidth(0.3)
    fig.subplots_adjust(left=0.035, right=0.997, top=0.935, bottom=0.115, wspace=0.04, hspace=0.42)
    # JPEG at quality 85 keeps the figure small for the submission system. A .pdf output wraps that JPEG
    # at 400 dpi, so LaTeX sees a 3.45-inch PDF of about 120 KB instead of 1 MB of losslessly stored panels.
    if str(out).endswith('.pdf'):
        import io
        from PIL import Image
        buf = io.BytesIO()
        fig.savefig(buf, format='jpg', dpi=400, pil_kwargs={'quality': 85, 'optimize': True})
        Image.open(buf).save(out, 'PDF', resolution=400)
    else:
        fig.savefig(out, dpi=400, **({'pil_kwargs': {'quality': 85, 'optimize': True}} if str(out).endswith(('.jpg', '.jpeg')) else {}))


def intensity_row(out, model='deit_small', path='n01534433/ILSVRC2012_val_00047333.JPEG'):
    """X21 in one row of six panels on one image with a smooth background, where the perturbation shows clearly:
    clean, C&W at kappa 0 and 20, and PGD at 8, 32 and 64/255. Below each attacked panel are the median PSNR and the
    FreqPress accuracy over all attacked images of that level (200 for C&W, 500 for PGD), not only the image shown."""
    import numpy as np
    root = c.OUT_ROOT / 'x21' / model
    cw_clean, pgd_clean = np.load(root / 'examples_clean_n200.npz'), np.load(root / 'examples_clean_n500.npz')
    i_cw, i_pgd = list(cw_clean['paths']).index(path), list(pgd_clean['paths']).index(path)
    assert (cw_clean['clean'][i_cw] == pgd_clean['clean'][i_pgd]).all()
    panels = [('Clean', None, cw_clean['clean'][i_cw])]
    panels += [(f'C&W\n$\\kappa={k}$', f'cw_k{k}', np.load(root / f'examples_cw_k{k}.npz')['adv'][i_cw]) for k in (0, 20)]
    panels += [(f'PGD\n{k}/255', f'pgd_eps{k}', np.load(root / f'examples_pgd_eps{k}.npz')['adv'][i_pgd]) for k in (8, 32, 64)]
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 5.5, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 6, figsize=(3.45, 0.98))
    for ax, (title, key, img) in zip(axes, panels):
        note = ''
        if key:
            d = json.loads((root / f'{key}.json').read_text())
            assert d['setting'].startswith('defense-unaware')
            note = f"{d['visibility']['psnr_db'][2]:.1f} dB\n{d['after_attack_freqpress']['percent']:.1f}%"
        ax.imshow(img.transpose(1, 2, 0))
        ax.set_title(title, pad=1.5, linespacing=1.0)
        ax.set_xlabel(note, labelpad=1.5, linespacing=1.05)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.3)
    fig.subplots_adjust(left=0.003, right=0.997, top=0.80, bottom=0.21, wspace=0.04)
    if str(out).endswith('.pdf'):
        import io
        from PIL import Image
        buf = io.BytesIO()
        fig.savefig(buf, format='jpg', dpi=400, pil_kwargs={'quality': 85, 'optimize': True})
        Image.open(buf).save(out, 'PDF', resolution=400)
    else:
        fig.savefig(out, dpi=400)


def cw_row(out, model='deit_small', path='n01534433/ILSVRC2012_val_00047333.JPEG', gain=5):
    """X21, C&W only, one row of six panels on one image with a smooth background: clean, C&W at kappa 0, 10, 20,
    then the image with its kappa 0 and kappa 20 perturbations magnified `gain` times, so the noise can be seen on the image.
    Below every panel are the median L2 norm over the 200 attacked images and the FreqPress accuracy on them."""
    import numpy as np
    root = c.OUT_ROOT / 'x21' / model
    clean_set = np.load(root / 'examples_clean_n200.npz')
    i = list(clean_set['paths']).index(path)
    clean = clean_set['clean'][i]
    adv = {k: np.load(root / f'examples_cw_k{k}.npz')['adv'][i] for k in (0, 10, 20)}
    res = {k: json.loads((root / f'cw_k{k}.json').read_text()) for k in (0, 10, 20)}
    assert all(d['setting'].startswith('defense-unaware') and d['n'] == 200 for d in res.values())
    # Every panel has the same two lines: the median L2 norm over the 200 attacked images, then the FreqPress accuracy.
    label = lambda l2, acc: f'$\\ell_2$ = {l2:.2f}\n{acc:.1f}%'
    panels = [('Clean\nimage', clean, label(0, res[0]['freqpress_clean']['percent']))]
    for k in (0, 10, 20):
        panels.append((rf'$\kappa={k}$' + '\nattacked', adv[k], label(res[k]['visibility']['l2'][2], res[k]['after_attack_freqpress']['percent'])))
    for k in (0, 20):
        # The image with its perturbation magnified: clean + gain * delta, so the bird stays recognisable.
        delta = adv[k].astype(float) / 255 - clean.astype(float) / 255
        shown = np.clip(clean.astype(float) / 255 + gain * delta, 0, 1)
        panels.append((rf'$\kappa={k}$' + f'\nnoise ×{gain}', (shown * 255).astype(np.uint8), label(res[k]['visibility']['l2'][2], res[k]['after_attack_freqpress']['percent'])))
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 5.5, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 6, figsize=(3.45, 0.98))
    for ax, (title, img, note) in zip(axes, panels):
        ax.imshow(img.transpose(1, 2, 0))
        ax.set_title(title, pad=1.5, linespacing=1.0)
        ax.set_xlabel(note, labelpad=1.5, linespacing=1.05)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.3)
    fig.subplots_adjust(left=0.003, right=0.997, top=0.80, bottom=0.21, wspace=0.04)
    if str(out).endswith('.pdf'):
        import io
        from PIL import Image
        buf = io.BytesIO()
        fig.savefig(buf, format='jpg', dpi=400, pil_kwargs={'quality': 85, 'optimize': True})
        Image.open(buf).save(out, 'PDF', resolution=400)
    else:
        fig.savefig(out, dpi=400)


FIGURES = {'fig9': fig9, 'tradeoff': tradeoff, 'intensity': intensity, 'intensity_row': intensity_row, 'cw_row': cw_row}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('figure', choices=FIGURES)
    p.add_argument('out')
    args = p.parse_args()
    FIGURES[args.figure](args.out)


if __name__ == '__main__':
    main()
