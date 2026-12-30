"""GFLOPs of the adversarially trained models of X14 and of the FreqPress classifiers, counted as in X20 (fvcore MACs at 224x224).

    python -m revision_eval.x14_flops
"""
import torch
import timm

from revision_eval import common as c
from revision_eval.x14 import load_newer, NEWER
from revision_eval.x20 import gflops
from robustbench.utils import load_model

MODELS = ['Salman2020Do_R18', 'Salman2020Do_R50', 'Salman2020Do_50_2', 'Singh2023Revisiting_ViT-B-ConvStem', 'Liu2023Comprehensive_Swin-B', 'Xu2024MIMIR_Swin-B']


def main():
    torch.set_grad_enabled(False)
    root = c.ROOT / 'robustbench'
    out = {}
    for name in MODELS:
        model = load_newer(name, root) if name in NEWER else load_model(model_name=name, model_dir=str(root), dataset='imagenet', threat_model='Linf')
        out[name] = {'gflops': gflops(model.eval()), 'parameters': sum(p.numel() for p in model.parameters())}
        print(name, out[name], flush=True)
    for name in ('resnet18.a1_in1k',):
        model = timm.create_model(name, pretrained=False).eval()
        out[name] = {'gflops': gflops(model), 'parameters': sum(p.numel() for p in model.parameters())}
        print(name, out[name], flush=True)
    c.write_json(c.OUT_ROOT / 'x14' / 'flops.json', out)


if __name__ == '__main__':
    main()
