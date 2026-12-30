# Evaluation for the revised FreqPress manuscript

This folder holds the code behind the new experiments of the revision: defense-aware (adaptive) attacks, black-box attacks, comparisons with other defenses, the small-dataset study, and the checks of the submitted tables. Each script runs one experiment, writes one JSON file per result, and skips results that already exist, so a stopped run can be started again. The original code in `attacks/` and `defenses/` is unchanged and is imported from here.

## Protocol

- Inputs are RGB on the [0,1] scale, and every ε is an ℓ∞ bound on that scale.
- Each model uses the published preprocessing of its checkpoint, and normalization is applied once, inside the classifier.
- Labels are ground truth. Images misclassified before an attack count as errors.
- Every adversarial image is checked against its bound and scored through the real pipeline, including 8-bit quantization and WebP encoding and decoding.
- Percentages carry 95% Wilson confidence intervals. The seed is 42.
- FreqPress uses D0 = 40, n = 2, q = 70 at 224×224.
- *Defense-unaware* attacks are crafted on the bare classifier. *Defense-aware* attacks see FreqPress: BPDA with the exact Butterworth gradient and WebP as identity (`filter`), BPDA with the whole pipeline as identity (`identity`), APGD-CE and APGD-DLR through both, EOT over random WebP quality, and the gradient-free Square attack. The reported defense-aware number is the per-image worst case over all of them.

## Setup

```bash
pip install -r requirements.txt
pip install git+https://github.com/fra31/auto-attack torchattacks scipy scikit-image fvcore lpips
pip install git+https://github.com/RobustBench/robustbench   # only for x14 and x14_flops
```

All data, third-party code and results live under one folder, `freqpress_data/` in the repository root by default. Point `FREQPRESS_ROOT` elsewhere if you keep it on another disk.

```
freqpress_data/
├── imagenet-mini/val/                  # ImageNet-Mini validation, 3,923 images in class folders
│                                       #   https://www.kaggle.com/datasets/ifigotin/imagenetmini-1000
├── imagenet/val/                       # full ImageNet validation, only for x15b, x19, probe_preprocess,
│                                       #   reproduce_table7 and x20 fd_check (class folders, or the flat
│                                       #   50,000 files with ILSVRC2012_devkit_t12/ beside val/)
├── checkpoints_resnet18_4datasets/     # ResNet-18 checkpoints for MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100 (x17)
├── data_small/                         # torchvision download folder for those four datasets (created by x17)
├── third_party/                        # official code of the compared defenses (x20, x23), see below
├── third_party_weights/                # their released weights (x20, x23), see below
├── robustbench/                        # RobustBench model cache (x14)
└── results/                            # every JSON and saved adversarial image
```

Environment variables, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `FREQPRESS_ROOT` | `freqpress_data` | the folder above |
| `FREQPRESS_VAL` | `$FREQPRESS_ROOT/imagenet-mini/val` | evaluation images |
| `FREQPRESS_FULL_VAL` | `$FREQPRESS_ROOT/imagenet/val` | full ImageNet validation |
| `FREQPRESS_OUT` | `$FREQPRESS_ROOT/results` | results |
| `FREQPRESS_CKPT` | `$FREQPRESS_ROOT/checkpoints_resnet18_4datasets` | x17 checkpoints |
| `FREQPRESS_THREADS` | `8` | CPU threads for WebP encoding |

Run everything from the repository root. Pretrained ImageNet classifiers come from `timm` and download on first use; the exact tags are in `common.py` (`MODELS`), for example DeiT-Small is `deit_small_patch16_224.fb_in1k`.

### Quick check

```bash
python -m unittest revision_eval.test_common -v
python -m revision_eval.run x02 --models deit_small --limit 32
python -m revision_eval.run x04_06 --models deit_small --limit 16 --eps 4_255
```

`--limit` takes a seeded subset and is for smoke tests only. Use a separate `FREQPRESS_OUT` for smoke runs, because finished results are never recomputed.

## Experiments on ImageNet-Mini

| Result | Command |
|---|---|
| Defense-unaware PGD, APGD-CE and AutoAttack | `python -m revision_eval.run x02 --models deit_small vit_base resnet18` |
| Defense-aware attacks (BPDA-PGD, BPDA-APGD, Square), per-image worst case | `python -m revision_eval.run x04_06 --models deit_small vit_base resnet18 --eps 1_255 2_255 4_255` |
| EOT over random WebP quality | `python -m revision_eval.more x07 --models deit_small` |
| Gradient-masking checks (more steps, larger ε) | `python -m revision_eval.more x08 --models deit_small` |
| Low-frequency attack | `python -m revision_eval.more x09 --models deit_small vit_base` |
| Transfer attacks (MI-FGSM from a surrogate) | `python -m revision_eval.more x10 --models deit_small vit_base resnet18` |
| Square attack (black-box) | `python -m revision_eval.more x11 --models deit_small resnet18` |
| Stages and their order | `python -m revision_eval.more x12 --models deit_small vit_base` |
| Other input transformations (JPEG, bit depth, TVM, random crop) | `python -m revision_eval.more x13 --models deit_small vit_base` |
| The same at 1/255 and 2/255 | `python -m revision_eval.x13s --models deit_small vit_base --eps 1_255 2_255` |
| Sensitivity to D0 and q | `python -m revision_eval.more x15 --models deit_small` |
| Choice of D0 and q on held-out images | `python -m revision_eval.x15b --models deit_small vit_base` |
| C&W and DeepFool | `python -m revision_eval.more x16 --models deit_small resnet18` |
| C&W at rising confidence κ and PGD at rising ε, with visibility | `python -m revision_eval.x21 --models deit_small resnet18` |
| PatchFool | `python -m revision_eval.more x18 --models deit_base` |
| Adversarially trained models (RobustBench) | `python -m revision_eval.x14 --models Salman2020Do_R18 Salman2020Do_R50 Salman2020Do_50_2 --limit 1000` |
| Their GFLOPs | `python -m revision_eval.x14_flops` |
| Randomized smoothing (noise-trained ResNet-50) | `python -m revision_eval.x20 rs --sigma 0.25` (also 0.50, 1.00) |
| Randomized smoothing on a standard DeiT-Small | `python -m revision_eval.x20 rs_plain --models deit_small --sigma 0.25` |
| Feature denoising (ResNet-152 Denoise) | `python -m revision_eval.x20 fd` |
| PatchCleanser | `python -m revision_eval.x20 pc --models deit_small deit_base vit_base masked_vit` (after x02) |
| FreqPress on the same 1,000 images | `python -m revision_eval.x20 fp_subset` and `python -m revision_eval.x20 fp --models resnet50 resnet152` |
| Cost (ms per image, forward passes, GFLOPs) | `python -m revision_eval.x20 cost` |
| AutoAttack on smoothing and PatchCleanser | `python -m revision_eval.x23` (after x02 and x20) |
| JPEG q = 75 on the saved AutoAttack images | `python -m revision_eval.aa_jpeg` (after x02) |
| Share of perturbation energy the filter keeps | `python -m revision_eval.energy --models deit_small vit_base resnet18` (after x02) |

`launch.sh GPU NAME "x02 --models deit_small" ...` runs a queue of these in the background with retries and a log.

### Third-party defenses (x20, x23)

The compared defenses run on their official code, unmodified, at pinned commits (listed in `x20.py`). The plan, fixed before any result, is in [X20_PLAN.md](X20_PLAN.md).

```bash
cd freqpress_data/third_party
git clone https://github.com/locuslab/smoothing && git -C smoothing checkout 78a4d949e4f627d000a78908e001f8ca66c92943
git clone https://github.com/inspire-group/PatchCleanser && git -C PatchCleanser checkout 6ec448862611386abb8f084645409256520ccad7
git clone https://github.com/facebookresearch/ImageNet-Adversarial-Training && git -C ImageNet-Adversarial-Training checkout 1ad68f08b8533083b0b8823ac3fd85cede191646
pip install --target pylib msgpack msgpack-numpy statsmodels patsy
```

Weights go in `freqpress_data/third_party_weights/`:

- `cohen/models/imagenet/resnet50/noise_{0.25,0.50,1.00}/checkpoint.pth.tar`, the released models of Cohen et al. (link in the locuslab/smoothing README),
- `patchcleanser/vit_base_patch16_224_cutout2_128_imagenet.pth`, the released masked-trained ViT-B of PatchCleanser,
- `fd/R152-Denoise.npz`, the released ResNet-152 Denoise model of ImageNet-Adversarial-Training. `x20_tf_check.py` compares the PyTorch port with the official TensorFlow model.

## Expected results

DeiT-Small on ImageNet-Mini validation, attacks crafted on the classifier. Each value is read from the result JSON of the listed script.

| Result | Script | Accuracy (%) | Images |
|---|---|---|---|
| Clean, no defense / with FreqPress | x02 | 79.02 / 71.86 | 3,923 |
| Defense-unaware AutoAttack 4/255, no defense / with FreqPress | x02 | 0.00 / 64.70 | 3,923 |
| Defense-unaware C&W, κ = 0, with FreqPress | x21 | 68.50 | 200 |
| Defense-unaware C&W, κ = 10, with FreqPress | x21 | 62.00 | 200 |
| Defense-unaware C&W, κ = 20, with FreqPress | x21 | 56.50 | 200 |
| FreqPress clean / AutoAttack 4/255 on the 1,000-image subset | x20 fp_subset | 73.40 / 66.30 | 1,000 |
| PatchCleanser on DeiT-Small, AutoAttack 4/255 | x23 | 1.00 | 1,000 |
| Smoothing σ = 0.25 on DeiT-Small, AutoAttack 4/255 | x23 | 45.70 | 1,000 |

FreqPress adds only 0.01044 GFLOPs per image, needs one forward pass, and works with any pretrained classifier without retraining.

## MNIST, Fashion-MNIST, CIFAR-10 and CIFAR-100

```bash
python -m revision_eval.x17 --datasets mnist fashionmnist cifar10 cifar100
```

This uses the ResNet-18 checkpoints in `checkpoints_resnet18_4datasets/` (set `FREQPRESS_CKPT` if they are elsewhere) and reports defense-unaware and defense-aware accuracy, attack success and perturbation norms.

## Verification of the submitted tables

These run on the full ImageNet validation set.

```bash
# The submitted DeiT-Small AutoAttack row (57.13% robust, 67.53% clean on all 50,000 images), with the original protocol
python -m revision_eval.reproduce_table7 --n 500 --seed 1    # random subset, with 95% intervals
python -m revision_eval.reproduce_table7 --n 0               # all 50,000 images (slow)

# The submitted rows under the corrected protocol; runs in chunks and resumes after a stop
FREQPRESS_VAL=freqpress_data/imagenet/val python -m revision_eval.x19 --model deit_small --batch-size 128 --jobs clean pgd10:0.05 pgd10:0.10 pgd10:0.15 apgd_ce:0.05 autoattack:4_255
FREQPRESS_VAL=freqpress_data/imagenet/val python -m revision_eval.probe_preprocess   # preprocessing that reproduces the submitted clean accuracies
FREQPRESS_VAL=freqpress_data/imagenet/val python -m revision_eval.x19_orig --model deit_small --images 5000   # original PGD protocol
```

`pgd10sub` in x19 uses the step size of the original scripts, min(2/255, ε/10), to separate its effect from the other protocol changes.

## FPGA output check

```bash
python -m revision_eval.h03 export                                # input pack and software outputs for the accelerator
python -m revision_eval.h03 compare --fpga-dir /path/to/fpga_outputs
python -m revision_eval.h03 selftest                              # the comparison run on the software outputs themselves
```

## Tables and figures

`tables.py` and `figures.py` build the manuscript rows and figures from the JSON results, so no number is typed by hand.

```bash
python -m revision_eval.tables x20          # also: clean_corrected, x03, x09, x10, x12, aware, blackbox, stages, x20_text
python -m revision_eval.figures cw_row cw_row.pdf    # also: fig9, tradeoff, intensity, intensity_row
```

## Files

| File | Contents |
|---|---|
| `common.py` | Protocol: model loading with each checkpoint's preprocessing, data split, FreqPress pipeline, BPDA wrappers, bounds checks, JSON output |
| `run.py` | x01 to x04_06: clean, defense-unaware and defense-aware runs |
| `more.py` | x07 to x18: EOT, gradient-masking checks, low-frequency, transfer, Square, stages, other transforms, sensitivity, C&W and DeepFool, PatchFool |
| `x13s.py`, `x14.py`, `x14_flops.py`, `x15b.py`, `x17.py`, `x19.py`, `x19_orig.py`, `x20.py`, `x21.py`, `x23.py` | one experiment each, described at the top of each file |
| `aa_jpeg.py`, `energy.py`, `h03.py` | JPEG baseline, energy analysis, FPGA comparison |
| `reproduce_table7.py` | standalone copy of the submitted AutoAttack evaluation |
| `probe_preprocess.py`, `x20_tf_check.py` | checks of preprocessing and of the feature-denoising port |
| `tables.py`, `figures.py` | manuscript tables and figures |
| `test_common.py` | protocol unit tests |
| `launch.sh` | background queue runner |
| `X20_PLAN.md` | the x20 comparison plan, written before its results |
