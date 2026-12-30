"""Does the PyTorch port of ResNet-152 Denoise match the official TensorFlow model? Compares logits on real images.
TensorFlow and PyTorch run in separate processes, because they clash over the GPU libraries when loaded together.

    python -m revision_eval.x20_tf_check images
    python revision_eval/x20_tf_check.py official
    python -m revision_eval.x20_tf_check compare
"""
from argparse import Namespace
import os
import sys

import numpy as np

ROOT = os.environ.get('FREQPRESS_ROOT', 'freqpress_data')
WORK = f'{ROOT}/results/x20/fd'
OFFICIAL = f'{ROOT}/third_party/ImageNet-Adversarial-Training'


def images():
    from revision_eval import x20
    x, y, _, _ = x20.load_images(x20.BICUBIC, 64)
    np.savez(f'{WORK}/check_tf_images.npz', x=x.numpy(), y=y.numpy())


def official():
    import tensorflow as tf
    v1 = tf.compat.v1
    v1.disable_v2_behavior()
    # The official code imports TensorFlow 1 names from the top level.
    sys.modules['tensorflow'] = v1
    sys.path.append(f'{ROOT}/third_party/pylib')
    sys.path.insert(0, OFFICIAL)
    from nets import ResNetDenoiseModel
    from tensorpack.tfutils.tower import TowerContext

    data = np.load(f'{WORK}/check_tf_images.npz')
    bgr = (data['x'].transpose(0, 2, 3, 1)[..., ::-1] * 255).astype(np.float32)
    model = ResNetDenoiseModel(Namespace(depth=152))
    image = v1.placeholder(tf.float32, (None, 224, 224, 3))
    with TowerContext('', is_training=False):
        logits = model.get_logits(tf.transpose(model.image_preprocess(image), [0, 3, 1, 2]))
    weights = np.load(f'{ROOT}/third_party_weights/fd/R152-Denoise.npz', allow_pickle=False)
    config = v1.ConfigProto()
    config.gpu_options.allow_growth = True
    with v1.Session(config=config) as sess:
        variables = v1.global_variables()
        for var in variables:
            var.load(weights[var.op.name], sess)
        out = np.concatenate([sess.run(logits, {image: bgr[i:i + 16]}) for i in range(0, len(bgr), 16)])
    np.savez(f'{WORK}/check_tf_logits.npz', logits=out, variables=len(variables), tensorflow=tf.__version__)


def compare():
    import torch
    from revision_eval import common as c
    from revision_eval import x20
    data, tf_out = np.load(f'{WORK}/check_tf_images.npz'), np.load(f'{WORK}/check_tf_logits.npz')
    port = x20.load_r152_denoise()
    with torch.no_grad():
        ours = torch.cat([port(b.cuda()).cpu() for b in torch.from_numpy(data['x']).split(16)]).numpy()
    theirs = tf_out['logits']
    result = {'images': len(ours), 'official_variables_loaded': int(tf_out['variables']), 'max_abs_logit_difference': float(np.abs(theirs - ours).max()), 'mean_abs_logit_difference': float(np.abs(theirs - ours).mean()),
              'same_top1': float((theirs.argmax(1) == ours.argmax(1)).mean()), 'official_accuracy': float((theirs.argmax(1) == data['y']).mean()), 'port_accuracy': float((ours.argmax(1) == data['y']).mean()),
              'tensorflow': str(tf_out['tensorflow']), 'official_commit': x20.COMMITS['facebookresearch/ImageNet-Adversarial-Training']}
    print(result)
    c.write_json(x20.out_dir('fd') / 'check_tf_logits.json', result)


if __name__ == '__main__':
    {'images': images, 'official': official, 'compare': compare}[sys.argv[1]]()
