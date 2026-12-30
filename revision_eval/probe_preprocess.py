"""Which preprocessing gives the submitted clean accuracies? Clean images only, all 50,000.

The released attacks/ scripts resize directly to 224x224 and use ImageNet statistics for every model, and their
undefended branch feeds [0,1] pixels to the model. This measures those choices next to each checkpoint's own.

    FREQPRESS_VAL=freqpress_data/imagenet/val python -m revision_eval.probe_preprocess
"""
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from revision_eval import common as c
from revision_eval.run import acc

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
NONE = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
BATCH = 128


def load_squashed():
    samples = c.flat_samples(c.VAL_DIR)
    resize = transforms.Resize((224, 224))

    def read(sample):
        with Image.open(sample[0]) as im:
            return torch.as_tensor(np.asarray(resize(im.convert('RGB')))).permute(2, 0, 1)

    return torch.stack(list(c.POOL.map(read, samples))), torch.tensor([s[1] for s in samples])


def accuracy(net, images, y, defend=False):
    ok = []
    for i in range(0, len(y), BATCH):
        x = images[i:i + BATCH].float().div(255)
        x = c.apply_pipeline(x) if defend else x
        with torch.no_grad():
            ok.append(net(x.to('cuda')).argmax(1).cpu().eq(y[i:i + BATCH]))
    return acc(torch.cat(ok))


def main():
    out = c.OUT_ROOT / 'x19_probe'
    out.mkdir(parents=True, exist_ok=True)
    images, y = load_squashed()
    for defend in (False, True):
        for name in c.MODELS:
            path = out / f"{name}_{'defended' if defend else 'bare'}.json"
            if path.exists():
                continue
            clf, cfg, _ = c.load_model(name, 'cuda')
            norms = {'imagenet': IMAGENET, 'checkpoint': (cfg['mean'], cfg['std'])}
            if not defend:
                norms['none'] = NONE
            result = {k: accuracy(c.PixelClassifier(clf.model, *v).to('cuda').eval(), images, y, defend) for k, v in norms.items()}
            c.write_json(path, {'model': name, 'resize': 'direct to 224x224', 'defended': defend, 'accuracy': result})
            print(name, 'defended' if defend else 'bare', {k: round(v['percent'], 2) for k, v in result.items()}, flush=True)


if __name__ == '__main__':
    main()
