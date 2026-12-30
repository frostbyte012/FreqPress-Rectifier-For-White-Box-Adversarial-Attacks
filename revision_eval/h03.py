"""H03: does the FPGA output match the software pipeline? (R3-3, R6-0b)

export   writes a small input pack for the hardware team: for each model, 100 seeded ImageNet-Mini images, clean and with the
         saved defense-unaware AutoAttack perturbation at 4/255 (X02), as PNG at 224x224 (the software size) and 256x256 (the
         accelerator size, bicubic). It also saves the software FreqPress outputs that the FPGA outputs are compared with.
compare  reads the accelerator's outputs (same file names, 224 or 256) and reports, per model and input type: PSNR and mean
         absolute difference against the software output, top-1 agreement, and accuracy of both, with 95% Wilson intervals.

    python -m revision_eval.h03 export
    python -m revision_eval.h03 compare --fpga-dir /path/to/fpga_outputs
    python -m revision_eval.h03 selftest     # compare run on the software outputs themselves: PSNR inf, 100% agreement
"""
import argparse
import hashlib
import json
import shutil

import numpy as np
from PIL import Image
import torch

from revision_eval import common as c
from revision_eval.run import acc

MODELS = ('deit_small', 'vit_base', 'resnet18')
N = 100
PACK = c.OUT_ROOT.parent / 'h03_pack'
OUT = c.OUT_ROOT / 'h03'
KINDS = ('clean', 'adv')


def indices(total):
    return sorted(np.random.default_rng(c.SEED).permutation(total)[:N].tolist())


def to_png(arr, path, size=None):
    im = Image.fromarray(np.ascontiguousarray(arr.transpose(1, 2, 0)))
    if size:
        im = im.resize((size, size), Image.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def export():
    manifest = {'n_per_model': N, 'seed': c.SEED, 'defense': c.DEFENSE, 'attack': 'X02 AutoAttack (standard), Linf 4/255, crafted on the undefended classifier',
                'files': {}}
    for name in MODELS:
        _, cfg, _ = c.load_model(name, 'cpu')
        images, labels, paths, split_hash = c.load_split(cfg)
        adv = np.load(c.OUT_ROOT / 'x02' / name / 'autoattack_eps4_255_adv.npz')['adv']
        idx = indices(len(images))
        clean = images[idx].numpy()
        attacked = adv[idx]
        ref = {}
        for kind, arr in (('clean', clean), ('adv', attacked)):
            for size in (224, 256):
                for i, a in zip(idx, arr):
                    to_png(a, PACK / f'inputs_{size}' / name / f'{kind}_{i:04d}.png', None if size == 224 else 256)
            ref[kind] = (c.apply_pipeline(torch.from_numpy(arr).float().div(255)) * 255).round().byte().numpy()
        np.savez_compressed(OUT / f'{name}_software.npz', idx=np.array(idx), labels=labels[idx].numpy(), clean=clean, adv=attacked,
                            ref_clean=ref['clean'], ref_adv=ref['adv'])
        manifest['files'][name] = {'indices': idx, 'paths': [paths[i] for i in idx], 'labels': labels[idx].tolist(), 'split_sha256': split_hash}
        print(name, 'exported', len(idx), flush=True)
    for size in (224, 256):
        for p in sorted((PACK / f'inputs_{size}').rglob('*.png')):
            manifest.setdefault('sha256', {})[str(p.relative_to(PACK))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (PACK / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    (PACK / 'README.txt').write_text(README)
    shutil.make_archive(str(PACK), 'zip', PACK)
    print('pack', PACK.with_suffix('.zip'), flush=True)


def psnr(a, b):
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean(axis=(1, 2, 3))
    return np.where(mse == 0, np.inf, 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-12)))


def read_fpga(folder, name, kind, idx):
    out = []
    for i in idx:
        cands = [folder / name / f'{kind}_{i:04d}.png', folder / f'inputs_224' / name / f'{kind}_{i:04d}.png', folder / f'inputs_256' / name / f'{kind}_{i:04d}.png']
        path = next((p for p in cands if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f'no FPGA output for {name}/{kind}_{i:04d}.png under {folder}')
        im = Image.open(path).convert('RGB')
        if im.size != (224, 224):
            im = im.resize((224, 224), Image.BICUBIC)
        out.append(np.asarray(im).transpose(2, 0, 1))
    return np.stack(out)


def compare(folder, tag):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    summary = {}
    for name in MODELS:
        net, _, _ = c.load_model(name, device)
        s = np.load(OUT / f'{name}_software.npz')
        y = torch.from_numpy(s['labels'])
        res = {}
        for kind in KINDS:
            sw = s[f'ref_{kind}']
            hw = read_fpga(folder, name, kind, s['idx'])
            p = psnr(hw, sw)
            pred_sw = c.predict(net, torch.from_numpy(sw).float().div(255), 64)
            pred_hw = c.predict(net, torch.from_numpy(hw).float().div(255), 64)
            res[kind] = {'psnr_db_median': float(np.median(p)), 'psnr_db_min': float(p.min()),
                         'mean_abs_diff_gray_levels': float(np.abs(hw.astype(float) - sw.astype(float)).mean()),
                         'top1_agreement': acc((pred_sw == pred_hw).numpy()),
                         'accuracy_software': acc((pred_sw == y).numpy()), 'accuracy_fpga': acc((pred_hw == y).numpy())}
        summary[name] = res
        print(name, json.dumps({k: {'psnr_median': round(v['psnr_db_median'], 2), 'agree': round(v['top1_agreement']['percent'], 1),
                                    'acc_sw': v['accuracy_software']['percent'], 'acc_fpga': v['accuracy_fpga']['percent']} for k, v in res.items()}), flush=True)
    c.write_json(OUT / f'compare_{tag}.json', {'fpga_dir': str(folder), 'n_per_model': N, 'results': summary})


README = """FreqPress H03: software and FPGA consistency (Reviewer 3 comment 3, Reviewer 6 general comment)

Please run the accelerator (or its bit-accurate Vitis HLS C simulation) on every PNG in ONE of the input folders:
  inputs_256/  the accelerator's 256x256 size (bicubic resize of the 224x224 images)
  inputs_224/  the software size, if your flow accepts 224x224
Each folder has deit_small/, vit_base/ and resnet18/, with clean_XXXX.png and adv_XXXX.png
(adv = defense-unaware AutoAttack, Linf 4/255; XXXX is the ImageNet-Mini index).

Return the FreqPress outputs (after the WebP stage) as PNG with the SAME relative paths, for example
  fpga_outputs/deit_small/clean_0012.png
and say: board run or C simulation, which input size you used, the fixed-point formats, and whether the WebP stage
is the full encoder or the 16x16 transform block only. manifest.json lists every file with its SHA-256.

We then run:  python -m revision_eval.h03 compare --fpga-dir fpga_outputs
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=('export', 'compare', 'selftest'))
    p.add_argument('--fpga-dir')
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == 'export':
        export()
    elif a.step == 'selftest':
        folder = c.OUT_ROOT.parent / 'smoke' / 'h03_selftest'
        for name in MODELS:
            s = np.load(OUT / f'{name}_software.npz')
            for kind in KINDS:
                for i, arr in zip(s['idx'], s[f'ref_{kind}']):
                    to_png(arr, folder / name / f'{kind}_{int(i):04d}.png')
        compare(folder, 'selftest')
    else:
        from pathlib import Path
        compare(Path(a.fpga_dir), 'fpga')


if __name__ == '__main__':
    main()
