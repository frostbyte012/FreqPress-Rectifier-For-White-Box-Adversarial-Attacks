# X20 plan, fixed on 2026-11-03 before any X20 result existed

Purpose: answer R1-10 (randomized smoothing, feature denoising, certified patch defenses) by running them, and compare with FreqPress on accuracy and cost. Every column below is reported for every method, whichever way it comes out. No parameter is changed after seeing results. A change after that point is listed at the end of this file with its reason.

Images: the same seeded 1,000 images of ImageNet-Mini val (seed 42) as X14. Each model uses its own published preprocessing. Certification uses a seeded 500 of those images.

## Methods

| Method | Model | Settings | Source |
|---|---|---|---|
| FreqPress | DeiT-Small, ViT-Base (existing per-image flags) | D0=40, n=2, q=70 | this work |
| FreqPress | ResNet-50 tv_in1k, ResNet-152 a1_in1k (new runs on the 1,000 images) | same | this work |
| Randomized smoothing | noise-trained ResNet-50, sigma 0.25, 0.50, 1.00 | n=100 for prediction, alpha=0.001, abstain counts as wrong; also n=1000 for clean accuracy; certification N0=100, N=10000 | Cohen et al., 2019 |
| Randomized smoothing, no retraining | standard DeiT-Small, sigma 0.25, 0.50 | clean and unaware only | model-agnostic check |
| Feature denoising | ResNet-152 Denoise, ported to PyTorch from the released weights | as released | Xie et al., 2019 |
| PatchCleanser | masked-trained ViT-Base (their checkpoint) | 32-pixel patch (about 2%), 6x6 masks, stride 33, mask 64 | Xiang et al., 2022 |
| PatchCleanser, no retraining | standard DeiT-Small, DeiT-Base, ViT-Base | same | model-agnostic check |

## Measures

1. Clean accuracy.
2. Unaware PGD-50, 4/255, alpha eps/4, crafted on the bare model (no noise, no masks, no FreqPress). Not defined for feature denoising, whose defense is inside the model.
3. Aware at 4/255, per-image worst case.
   - FreqPress: BPDA PGD, APGD-CE, APGD-DLR with both surrogates, plus Square.
   - Smoothing: PGD-EOT (50 steps, 32 noise samples per step) and AutoAttack rand (APGD-CE, APGD-DLR, EOT 20), scored on the smoothed classifier.
   - Feature denoising: standard AutoAttack.
   - PatchCleanser: not applicable to this budget, marked outside its threat model.
4. Certified accuracy, where the method has one. Smoothing: L2 radii 0.25, 0.5, 1.0. PatchCleanser: one contiguous 32-pixel patch. FreqPress has none, and the table says so.
5. PatchFool on DeiT-Base with 1, 2 and 4 patches, on the X18 witnesses, for FreqPress and PatchCleanser. Aware version on the X18 500 images: PatchFool through the 36 first-round masks, scored on full double masking.
6. Cost on one machine: milliseconds per image on GPU and CPU including the defense, forward passes per image, model GFLOPs from fvcore, parameters, whether retraining is needed.

## Checks that the comparators are set up correctly

- Feature denoising port: clean accuracy on the full 50,000 validation images against the published 65.3%, and targeted PGD-100 at 16/255 on the 1,000 images against the published 54.5% error and 26.6% attack success.
- Smoothing: certified accuracy against Cohen et al. at the same sigma and radius, allowing for N=10000 instead of 100000.
- PatchCleanser: clean and certified accuracy on the masked-trained ViT-Base against the paper.

## Limits to state wherever these results appear

- The L2 certificate of smoothing and the patch certificate of PatchCleanser are guarantees. FreqPress has no guarantee.
- An L2 radius r only implies an Linf guarantee of r / 388 on 224x224 images.
- Attacks on smoothing and PatchCleanser are the strongest practical here, not exhaustive. Their empirical numbers are upper bounds.
- ImageNet-Mini is not the set the published numbers use.

## Changes after results started

Made on 2026-11-03, with the method and measures above unchanged. The only reportable numbers seen by then were two checks, smoothing clean accuracy at sigma 0.25 (68.10%) and feature denoising clean accuracy on the full validation set (64.15%), and neither changed any setting:

- Smoothing uses the official locuslab/smoothing code (core.py Smooth, architectures.py) at commit 78a4d949. Its predict and certify replace my versions. The only compatibility step is that SciPy's removed binom_test is mapped to binomtest, the same two-sided test. Smoke results were identical to my earlier version.
- PatchCleanser uses the official inspire-group/PatchCleanser code (utils/defense.py, utils/setup.py) at commit 6ec44886. Its gen_mask_set, double_masking, double_masking_precomputed, certify_precomputed and get_model replace mine. The two-mask loop follows pc_certification.py, which cannot be imported. The forward-pass counter is mine and only counts.
- Feature denoising uses the official weights. The official code is TensorFlow 1 and cannot be attacked by the PyTorch AutoAttack, so the attacks run on a PyTorch port. The port was checked against the official graph (facebookresearch/ImageNet-Adversarial-Training at commit 1ad68f08, TensorFlow 2.19, CPU with XLA): same top-1 on all 64 images, largest logit difference 0.0075. See fd/check_tf_logits.json.
- A first version of the port used the wrong input scaling. The official model reads [-1,1]. A smoke test showed about 3% accuracy and it was fixed before any reported run.
- PGD-EOT on smoothing and PatchFool through the masks are my attacks, following Salman et al., 2019 and Fu et al. AutoAttack comes from the autoattack package.
- CPU time is one forward pass of the model, because the official smoothing and PatchCleanser code is tied to CUDA. Their CPU cost is that time multiplied by the forward passes.

Made on 2026-11-04, after all accuracy results were in. Neither changes a method, setting or accuracy:

- FreqPress on ResNet-50 and ResNet-152 was started early on idle GPU 0 instead of waiting at the end of the GPU 1 queue. The later queue entry found the results finished and skipped them.
- The first timing run had no row for PatchCleanser on the standard ViT-Base. A row was added and the whole timing job was rerun on idle GPUs, so all reported times come from one run. The first run is kept as cost/cost_without_plain_vit.json.
- GFLOPs are counted for classifier forward passes only. The defense's own operations are left out, and the manuscript caption says so. WebP has no standard count. The filter stage is 0.024 GFLOPs by the arithmetic in the cost task (results/x20/cost/cost.json), against 0.01044 in the submitted Table 6 (Table 7 in the revised numbering), an unresolved difference that is negligible against the classifier.
- PatchCleanser latency uses a batch size of one, the setting its authors report, and smoothing uses a batch of 100 as its official code does. Batching could shorten PatchCleanser's latency, so forward passes and GFLOPs are the comparison that does not depend on this choice.
- Published checks: PatchCleanser 83.9 / 62.1 from Table 2 of the paper (PC-ViT, 2% patch). Smoothing from the official repo's data/certify files, with N=100000; the sigma 0.25 file holds 427 images, not 500.
