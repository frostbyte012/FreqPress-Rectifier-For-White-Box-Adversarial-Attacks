"""Print manuscript tables from the saved result JSONs, so no reported number is typed by hand.

    python -m revision_eval.tables x03
"""
import argparse
import json

from revision_eval import common as c

NAMES = {'deit_small': 'DeiT-Small', 'deit_base': 'DeiT-Base', 'vit_small': 'ViT-Small', 'vit_base': 'ViT-Base', 'resnet18': 'ResNet-18', 'resnet152': 'ResNet-152'}


def load(exp, model, key):
    return json.loads((c.OUT_ROOT / exp / model / f'{key}.json').read_text())


def blue(text):
    return r'\textcolor{blue}{' + text + '}'


def pct(entry):
    return blue(f"{entry['percent']:.2f}\\%")


def half_width(entry):
    low, high = entry['ci95']
    return (high - low) / 2


def x03():
    models = ('deit_base', 'resnet152', 'vit_small', 'vit_base')
    rows = [('No Attack', {m: (load('x03', m, 'fgsm_eps0.05')['clean'], load('x03', m, 'fgsm_eps0.05')['defended_clean']) for m in models})]
    for attack, label in (('fgsm', 'FGSM'), ('ifgsm', 'iFGSM')):
        for eps in ('0.05', '0.10', '0.15', '0.20'):
            cells = {}
            for m in models:
                d = load('x03', m, f'{attack}_eps{eps}')
                cells[m] = (d['attacked_bare'], d['attacked_defended'])
            rows.append((f'{label} ($\\epsilon={float(eps):g}$)', cells))
    widest = max(half_width(e) for _, cells in rows for pair in cells.values() for e in pair)
    print(f'% widest 95% half-width: {widest:.2f} points')
    for label, cells in rows:
        print(label + ' & ' + ' & '.join(f'{pct(cells[m][0])} & {pct(cells[m][1])}' for m in models) + r' \\')


def x10():
    """Transfer attacks. Every defense is scored on the same adversarial images."""
    defenses = ('none', 'freqpress', 'webp', 'filter', 'jpeg')
    widest = 0
    for m in ('deit_small', 'vit_base', 'resnet18'):
        first = load('x10', m, 'transfer_pgd_eps4_255')
        print(f"\\multirow{{5}}{{*}}{{{blue(NAMES[m] + ' / ' + NAMES[first['surrogate']])}}} & {blue('No Attack')} & " + ' & '.join(pct(first['clean'][d]) for d in defenses) + r' \\')
        for key, label in (('pgd_eps4_255', 'PGD, 4/255'), ('mi_eps4_255', 'MI-FGSM, 4/255'), ('pgd_eps8_255', 'PGD, 8/255'), ('mi_eps8_255', 'MI-FGSM, 8/255')):
            d = load('x10', m, f'transfer_{key}')
            widest = max(widest, *(half_width(d['attacked'][k]) for k in defenses))
            print(f" & {blue(label)} & " + ' & '.join(pct(d['attacked'][k]) for k in defenses) + r' \\')
        print(r'\hline')
    print(f'% widest 95% half-width: {widest:.2f} points')


def x12():
    """Component and order controls. The defense-aware column uses a 500-image subset, the others all images."""
    labels = {'none': 'No Defense', 'filter': 'Filter only', 'webp': 'WebP only', 'freqpress': 'Filter, then WebP (FreqPress)', 'webp_filter': 'WebP, then filter'}
    for name, label in labels.items():
        cells = []
        for m in ('deit_small', 'vit_base'):
            d = load('x12', m, name)
            cells += [d['clean'], d['unaware_pgd50'], d['transfer_mi'], d['aware_pgd50']]
        print(blue(label) + ' & ' + ' & '.join(pct(e) for e in cells) + r' \\')


def x09():
    """Low-frequency attack through the pipeline: one row per model, one column per passband radius."""
    for m in ('deit_small', 'vit_base'):
        r16, r32 = load('x09', m, 'lowfreq_r16'), load('x09', m, 'lowfreq_r32')
        worst = load('x09', m, 'lowfreq_union')['worst_case']
        print(f"{blue(NAMES[m])} & {pct(r16['defended_clean'])} & {pct(r16['attacked_defended'])} & {pct(r32['attacked_defended'])} & {pct(worst)} " + r'\\')
        print(f"% out-of-band energy, r16 p95 {r16['out_of_band_energy_p95']:.4f}, r32 p95 {r32['out_of_band_energy_p95']:.4f}, worst half-width {half_width(r16['attacked_defended']):.2f}")


def num(entry):
    return blue(f"{entry['percent']:.2f}")


def missing(text='pending'):
    return blue(text)


def aware():
    """Defense-aware table, one column per model and budget. Unfinished runs print as pending."""
    models = ('deit_small', 'vit_base', 'resnet18')
    budgets = (('4_255', '4/255'), ('0.05', '0.05'))
    rows = [('PGD, filter', 'bpda_pgd_filter'), ('PGD, identity', 'bpda_pgd_identity'), ('APGD-CE, filter', 'bpda_apgd_ce_filter'), ('APGD-CE, identity', 'bpda_apgd_ce_identity'),
            ('APGD-DLR, filter', 'bpda_apgd_dlr_filter'), ('APGD-DLR, identity', 'bpda_apgd_dlr_identity')]

    def cell(m, name):
        path = c.OUT_ROOT / 'x04_06' / m / f'{name}.json'
        return json.loads(path.read_text()) if path.exists() else None

    def row(label, get):
        print(blue(label) + ' & ' + ' & '.join(get(m, tag) for tag, _ in budgets for m in models) + r' \\')

    def clean(m, tag):
        d = cell(m, f'bpda_pgd_filter_eps{tag}')
        return num(d['defended_clean']) if d else missing()
    row('No Attack', clean)
    for label, name in rows:
        row(label, lambda m, tag, name=name: num(cell(m, f'{name}_eps{tag}')['attacked_defended']) if cell(m, f'{name}_eps{tag}') else missing())
    print(r'\hline')
    row('Worst case per image', lambda m, tag: num(cell(m, f'worst_case_eps{tag}')['worst_case_defended']) if cell(m, f'worst_case_eps{tag}') else missing())
    for radius in (16, 32):
        def low(m, tag, radius=radius):
            path = c.OUT_ROOT / 'x09' / m / f'lowfreq_r{radius}.json'
            return num(json.loads(path.read_text())['attacked_defended']) if tag == '4_255' and path.exists() else blue('--')
        row(f'Low-freq., radius {radius}', low)


def blackbox():
    """Strongest transfer attack and the Square attack at its full budget."""
    defenses = ('none', 'freqpress', 'webp', 'filter', 'jpeg')
    for m in ('deit_small', 'vit_base', 'resnet18'):
        d = load('x10', m, 'transfer_mi_eps8_255')
        print(f"{blue(NAMES[m] + ' / ' + NAMES[d['surrogate']])} & {blue('No Attack')} & " + ' & '.join(num(d['clean'][k]) for k in defenses) + r' \\')
        print(f" & {blue('MI-FGSM, 8/255')} & " + ' & '.join(num(d['attacked'][k]) for k in defenses) + r' \\')
        if m != 'vit_base':
            cells = [load('x11', m, f'square_{k}')['accuracy_after_queries']['5000'] if k != 'filter' else None for k in defenses]
            print(f" & {blue('Square, 5,000 queries')} & " + ' & '.join(blue(f'{v:.2f}' if v is not None else '--') for v in cells) + r' \\')
        print(r'\hline')


def stages():
    """Stages, order and other input transformations on the same images."""
    columns = ('clean', 'unaware_pgd50', 'transfer_mi', 'aware_pgd50')
    for label, exp, name in (('No Defense', 'x12', 'none'), ('Filter only', 'x12', 'filter'), ('WebP only', 'x12', 'webp'), ('FreqPress (filter, then WebP)', 'x12', 'freqpress'), ('WebP, then filter', 'x12', 'webp_filter'),
                             ('JPEG, $q=20$', 'x13', 'jpeg_q20'), ('Bit depth, 2 bits', 'x13', 'bit_depth_2'), ('TVM, weight 0.1', 'x13', 'tvm_w0.1'), ('Random crop, ratio 0.9', 'x13', 'crop_0.9')):
        cells = [load(exp, m, name)[k] for m in ('deit_small', 'vit_base') for k in columns]
        print(blue(label) + ' & ' + ' & '.join(num(e) for e in cells) + r' \\')


def x20_values():
    """Everything X20 reports, read from the saved JSONs. Smoothing and PatchCleanser are the authors' released code."""
    root = c.OUT_ROOT / 'x20'
    read = lambda *parts: json.loads(root.joinpath(*parts).read_text())
    cost = read('cost', 'cost.json')['results']
    pipeline = cost['freqpress_pipeline_only']['cpu_ms_one_thread']
    flops = lambda name: cost[f'{name}_flops']['gflops']
    cpu = lambda name: cost[name]['cpu_ms_one_forward_pass_8_threads']
    rows = {}
    for m in ('deit_small', 'vit_base'):
        d = read('fp_subset', f'{m}.json')
        rows[f'fp_{m}'] = dict(clean=d['clean_defended'], unaware=d['unaware_pgd50_defended'], aware=d['worst_case_aware'], passes=1, gflops=flops(m), gpu=cost[m]['gpu_ms'] + pipeline, cpu=cpu(m) + pipeline, retrain=False)
    for m in ('resnet50', 'resnet152'):
        d, w = load('x20_fp', m, 'pgd50_eps4_255'), load('x20_fp', m, 'worst_case_eps4_255')
        rows[f'fp_{m}'] = dict(clean=d['defended_clean'], unaware=d['attacked_defended'], aware=w['worst_case_defended'], passes=1, gflops=flops(m), gpu=cost[m]['gpu_ms'] + pipeline, cpu=cpu(m) + pipeline, retrain=False)
    for sigma in ('0.25', '0.50', '1.00'):
        folder = ('rs', f'sigma{sigma}')
        rows[f'rs_{sigma}'] = dict(clean=read(*folder, 'clean_n100.json')['accuracy'], clean_n1000=read(*folder, 'clean_n1000.json')['accuracy'], unaware=read(*folder, 'unaware_pgd50.json')['accuracy'], aware=read(*folder, 'worst_case.json')['worst_case'],
                                   certified=read(*folder, 'certify.json')['certified_l2']['0.50'], passes=100, gflops=100 * flops('resnet50_noise'), gpu=cost['smoothing_n100']['gpu_ms'], cpu=100 * cpu('smoothing_n100'), retrain=True)
    rows['fd'] = dict(clean=read('fd', 'clean.json')['accuracy'], aware=read('fd', 'autoattack.json')['accuracy'], passes=1, gflops=flops('r152_denoise'), gpu=cost['feature_denoising']['gpu_ms'], cpu=cpu('feature_denoising'), retrain=True)
    for m, timing, gf in (('deit_small', 'patchcleanser_deit_small_plain', 'deit_small'), ('deit_base', 'patchcleanser_deit_base_plain', 'deit_base'), ('vit_base', 'patchcleanser_vit_base_plain', 'vit_base'), ('masked_vit', 'patchcleanser_vit_base_masked', 'vit_base')):
        d = read('pc', m, 'map_summary.json')
        unaware = root / 'pc' / m / 'unaware_pgd50.json'
        rows[f'pc_{m}'] = dict(clean=d['clean'], unaware=json.loads(unaware.read_text())['accuracy'] if unaware.exists() else None, certified=d['certified_one_patch'], passes=d['passes_mean'], gflops=d['passes_mean'] * flops(gf), gpu=cost[timing]['gpu_ms'], cpu=d['passes_mean'] * cpu(timing), retrain=m == 'masked_vit')
    return rows


def x20():
    """Other defense families on the same 1,000 images, one row per method and classifier."""
    rows = x20_values()
    labels = (('fp_deit_small', r'\textit{FreqPress}', 'DeiT-Small'), ('fp_vit_base', r'\textit{FreqPress}', 'ViT-Base'), ('fp_resnet50', r'\textit{FreqPress}', 'ResNet-50'), ('fp_resnet152', r'\textit{FreqPress}', 'ResNet-152'),
              ('rs_0.25', r'Smoothing, $\sigma=0.25$', 'ResNet-50, noise'), ('rs_0.50', r'Smoothing, $\sigma=0.50$', 'ResNet-50, noise'), ('rs_1.00', r'Smoothing, $\sigma=1.00$', 'ResNet-50, noise'), ('fd', 'Feature denoising', 'ResNet-152 Denoise'),
              ('pc_deit_small', 'PatchCleanser', 'DeiT-Small'), ('pc_deit_base', 'PatchCleanser', 'DeiT-Base'), ('pc_vit_base', 'PatchCleanser', 'ViT-Base'), ('pc_masked_vit', 'PatchCleanser', 'ViT-Base, masked'))
    for key, method, model in labels:
        r = rows[key]
        cell = lambda name, absent='--': num(r[name]) if r.get(name) else blue(absent)
        aware = blue('Outside') if key.startswith('pc_') else cell('aware')
        unaware = blue(f"{r['unaware']['percent']:.2f}$^{{\\dagger}}$") if key.startswith('pc_') and r.get('unaware') else cell('unaware')
        certified = cell('certified', 'None')
        cells = [blue(method), blue(model), cell('clean'), unaware, aware, certified, blue(f"{r['passes']:.1f}" if key.startswith('pc_') else str(r['passes'])), blue(f"{r['gflops']:.2f}"), blue(f"{r['gpu']:.2f}"), blue(f"{r['cpu']:.0f}"), blue('Yes' if r['retrain'] else 'No')]
        print(' & '.join(cells) + r' \\')
        if key in ('fp_resnet152', 'fd'):
            print(r'\hline')


def x20_text():
    """The manuscript paragraphs on X20. Every figure is filled in from the saved JSONs."""
    rows = x20_values()
    root = c.OUT_ROOT / 'x20'
    read = lambda *parts: json.loads(root.joinpath(*parts).read_text())
    plain = {s: read('rs_plain', f'deit_small_sigma{s}', 'clean_n100.json')['accuracy'] for s in ('0.25', '0.50')}
    full = read('fd', 'check_clean_full_val.json')
    logits = read('fd', 'check_tf_logits.json')
    assert logits['same_top1'] == 1.0
    fool = {k: json.loads((c.OUT_ROOT / 'x18' / 'deit_base' / f'patchfool_{k}.json').read_text()) for k in ('1', '2', '4', 'aware_1', 'aware_2', 'aware_4')}
    pc_fool = {k: read('pc', 'deit_base', f'patchfool_{k}.json')['accuracy'] for k in ('1', '2', '4', 'aware_1', 'aware_2', 'aware_4')}
    pc_keys = ('pc_deit_small', 'pc_deit_base', 'pc_vit_base', 'pc_masked_vit')
    fp_keys = ('fp_deit_small', 'fp_vit_base', 'fp_resnet50', 'fp_resnet152')
    rs_keys = ('rs_0.25', 'rs_0.50', 'rs_1.00')
    two = lambda e: f"{e['percent']:.2f}"
    span = lambda keys, name: (min(rows[k][name]['percent'] for k in keys), max(rows[k][name]['percent'] for k in keys))
    values = {
        'FP_S': two(rows['fp_deit_small']['clean']), 'FP_V': two(rows['fp_vit_base']['clean']), 'FP_50': two(rows['fp_resnet50']['clean']), 'FP_152': two(rows['fp_resnet152']['clean']),
        'FD': two(rows['fd']['clean']), 'FD_FULL': two(full['accuracy']), 'FD_PUB': f"{100 - full['published_clean_error']:.2f}", 'FD_AA': two(rows['fd']['aware']), 'CHECKED': str(logits['images']),
        'RS25': two(rows['rs_0.25']['clean']), 'RS25K': two(rows['rs_0.25']['clean_n1000']), 'RS50': two(rows['rs_0.50']['clean']), 'RS100': two(rows['rs_1.00']['clean']),
        'RS_CERT': two(rows['rs_0.25']['certified']), 'PC_M': two(rows['pc_masked_vit']['clean']), 'PC_M_C': two(rows['pc_masked_vit']['certified']),
        'PC_S': two(rows['pc_deit_small']['clean']), 'PC_V': two(rows['pc_vit_base']['clean']),
        'PLAIN25': two(plain['0.25']), 'PLAIN50': two(plain['0.50']),
        'G_FP': f"{rows['fp_deit_small']['gflops']:.2f}", 'G_FD': f"{rows['fd']['gflops']:.2f}", 'G_RS': f"{rows['rs_0.25']['gflops']:.2f}",
        'G_PC_LOW': f"{min(rows[k]['gflops'] for k in pc_keys):.2f}", 'G_PC_HIGH': f"{max(rows[k]['gflops'] for k in pc_keys):.2f}",
        'P_LOW': f"{min(rows[k]['passes'] for k in pc_keys):.0f}", 'P_HIGH': f"{max(rows[k]['passes'] for k in pc_keys):.0f}",
        'MS_FP': f"{rows['fp_deit_small']['gpu']:.2f}", 'MS_FD': f"{rows['fd']['gpu']:.2f}", 'MS_RS': f"{rows['rs_0.25']['gpu']:.2f}", 'MS_PC': f"{rows['pc_deit_small']['gpu']:.2f}", 'MS_152': f"{rows['fp_resnet152']['gpu']:.2f}",
        'U_FP_LOW': f"{span(fp_keys, 'unaware')[0]:.2f}", 'U_FP_HIGH': f"{span(fp_keys, 'unaware')[1]:.2f}", 'U_RS_LOW': f"{span(rs_keys, 'unaware')[0]:.2f}", 'U_RS_HIGH': f"{span(rs_keys, 'unaware')[1]:.2f}",
        'U_PC_S': two(rows['pc_deit_small']['unaware']), 'U_PC_V': two(rows['pc_vit_base']['unaware']),
        'A_FP_LOW': f"{span(fp_keys, 'aware')[0]:.2f}", 'A_FP_HIGH': f"{span(fp_keys, 'aware')[1]:.2f}", 'A_RS_LOW': f"{span(rs_keys, 'aware')[0]:.2f}", 'A_RS_HIGH': f"{span(rs_keys, 'aware')[1]:.2f}",
        'F1': two(fool['1']['attacked_defended']), 'F2': two(fool['2']['attacked_defended']), 'F4': two(fool['4']['attacked_defended']),
        'P1': two(pc_fool['1']), 'P2': two(pc_fool['2']), 'P4': two(pc_fool['4']),
        'FA1': two(fool['aware_1']['attacked_defended']), 'FA2': two(fool['aware_2']['attacked_defended']), 'FA4': two(fool['aware_4']['attacked_defended']),
        'PA1': two(pc_fool['aware_1']), 'PA2': two(pc_fool['aware_2']), 'PA4': two(pc_fool['aware_4']),
    }
    text = X20_TEXT
    for name in sorted(values, key=len, reverse=True):
        text = text.replace(f'<{name}>', values[name])
    assert '<' not in text.replace('<!', ''), text
    print(text)


X20_TEXT = r"""\textcolor{blue}{\textbf{Randomized smoothing, feature denoising, and certified patch defense.} We run three further defense families with the authors' released code and weights on the same 1,000 images (Table~\ref{tab:other_defenses}): randomized smoothing~\cite{cohen2019certified}, feature denoising~\cite{xie2019feature}, and PatchCleanser~\cite{xiang2022patchcleanser}. Since the released feature-denoising code is in TensorFlow, we attack a PyTorch port of its weights, whose top-1 predictions match the released model on all <CHECKED> images checked. As checks on the setup, the port reaches <FD_FULL>\% on the 50,000 ImageNet validation images (<FD_PUB>\% published), PatchCleanser on its masked-trained ViT-Base reaches <PC_M>\% clean and <PC_M_C>\% certified accuracy (83.90\% and 62.10\% published, on the full validation set), and smoothing at $\sigma=0.25$ certifies <RS_CERT>\% at $\ell_2$ radius 0.5, against 49.40\% in the authors' released results on other images.}

\textcolor{blue}{\textit{FreqPress} needs one forward pass per image, against 100 for smoothing and <P_LOW> to <P_HIGH> on average for PatchCleanser. In the classifier, this is <G_FP> GFLOPs for \textit{FreqPress} on DeiT-Small, against <G_RS> for smoothing and <G_PC_LOW> to <G_PC_HIGH> for PatchCleanser. Its GPU latency with DeiT-Small is <MS_FP>~ms including the pipeline, against <MS_RS>~ms for smoothing and <MS_PC>~ms for PatchCleanser at a batch size of one, the setting its authors report. Feature denoising also needs one pass (<G_FD> GFLOPs) and is close in latency at <MS_FD>~ms, and \textit{FreqPress} on ResNet-152 is slower at <MS_152>~ms. \textit{FreqPress} and PatchCleanser need no retraining, whereas feature denoising requires adversarial training and smoothing requires noise training: smoothing on the unmodified DeiT-Small reaches <PLAIN25>\% clean at $\sigma=0.25$ and <PLAIN50>\% at $\sigma=0.50$, against <FP_S>\% for \textit{FreqPress} on the same model. The clean accuracy of \textit{FreqPress} on DeiT-Small (<FP_S>\%), ViT-Base (<FP_V>\%), and ResNet-152 (<FP_152>\%) is above that of feature denoising (<FD>\%) and of smoothing at $\sigma=0.50$ and $1.00$ (<RS50>\% and <RS100>\%). It depends on the classifier against smoothing at $\sigma=0.25$ (<RS25>\%, or <RS25K>\% with 1,000 samples per image): the confidence intervals overlap on DeiT-Small, and on ResNet-50, the architecture used by smoothing, \textit{FreqPress} is lower at <FP_50>\%. Against defense-unaware PGD, \textit{FreqPress} keeps <U_FP_LOW>\% to <U_FP_HIGH>\%, against <U_RS_LOW>\% to <U_RS_HIGH>\% for smoothing. PatchCleanser falls to <U_PC_S>\% and <U_PC_V>\%, but a global perturbation is outside its threat model, so this comparison does not apply.}

\textcolor{blue}{The trade-offs lie in stronger adversaries and guarantees. Under defense-aware attacks at $\epsilon=4/255$, \textit{FreqPress} falls to <A_FP_LOW>\%--<A_FP_HIGH>\%, against <FD_AA>\% for feature denoising under AutoAttack~\cite{croce2020reliable} and <A_RS_LOW>\%--<A_RS_HIGH>\% for smoothing under PGD with EOT, after Salman et al.~\cite{salman2019provably}, and AutoAttack. These attacks are not exhaustive, so these figures are upper bounds. Smoothing and PatchCleanser give certified guarantees and \textit{FreqPress} gives none, although an $\ell_2$ radius of 0.5 implies only about $0.33/255$ in $\ell_\infty$ and the patch certificate covers one 32-pixel patch, so neither covers the $\ell_\infty$ budget used here. PatchCleanser also has higher clean accuracy than \textit{FreqPress} on the same classifiers (<PC_S>\% against <FP_S>\% on DeiT-Small, and <PC_V>\% against <FP_V>\% on ViT-Base), so the choice between them is one of certified robustness and accuracy against computational cost. Under PatchFool crafted on the undefended DeiT-Base (3,923 images), \textit{FreqPress} keeps <F1>\%, <F2>\%, and <F4>\% at 1, 2, and 4 patches, against <P1>\%, <P2>\%, and <P4>\% for PatchCleanser, whose design covers one patch. When the attack knows the defense (500 images), PatchCleanser leads with <PA1>\%, <PA2>\%, and <PA4>\%, against <FA1>\%, <FA2>\%, and <FA4>\%.}"""


def clean_corrected():
    """Clean accuracy of both branches on 50,000 images with each checkpoint's own preprocessing (x19)."""
    for m in ('deit_small', 'deit_base', 'vit_small', 'vit_base', 'resnet18', 'resnet50', 'resnet152'):
        d = load('x19', m, 'clean')
        print(m, f"{d['clean']['percent']:.2f} {d['defended_clean']['percent']:.2f} {d['clean']['percent'] - d['defended_clean']['percent']:.2f}")


TABLES = {'clean_corrected': clean_corrected, 'x03': x03, 'x09': x09, 'x10': x10, 'x12': x12, 'aware': aware, 'blackbox': blackbox, 'stages': stages, 'x20': x20, 'x20_text': x20_text}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('table', choices=TABLES)
    TABLES[p.parse_args().table]()


if __name__ == '__main__':
    main()
