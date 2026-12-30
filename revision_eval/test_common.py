"""Protocol checks that must pass before any reported run. python -m unittest revision_eval.test_common -v"""
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import transforms
import unittest

from defenses.freqpress import normalize_tensor, preprocess_batch_butterworth_webp
from revision_eval import common as c


def images(n=4, seed=0):
    """Smooth random images plus noise, so WebP has real content to code."""
    g = torch.Generator().manual_seed(seed)
    base = nn.functional.interpolate(torch.rand(n, 3, 14, 14, generator=g), size=224, mode='bilinear', align_corners=False)
    return (base + 0.02 * torch.randn(n, 3, 224, 224, generator=g)).clamp(0, 1)


class Linear(nn.Module):
    """A small differentiable classifier with a known decision boundary."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x):
        s = (x.mean((1, 2, 3)) - 0.5) * 100 * self.w
        return torch.stack([-s, s], 1)


class Protocol(unittest.TestCase):
    def test_pipeline_matches_original_defense(self):
        x = images()
        ours = normalize_tensor(c.apply_pipeline(x))
        original = preprocess_batch_butterworth_webp(x, cutoff=40, order=2, quality=70)
        self.assertTrue(torch.equal(ours, original))

    def test_pipeline_is_deterministic(self):
        x = images()
        self.assertTrue(torch.equal(c.apply_pipeline(x), c.apply_pipeline(x)))

    def test_order_control_differs_from_freqpress(self):
        x = images()
        self.assertFalse(torch.equal(c.apply_pipeline(x, 'freqpress'), c.apply_pipeline(x, 'webp_filter')))

    def test_torch_filter_matches_numpy_filter(self):
        x = images(2)[0]
        pil = transforms.ToPILImage()(x)
        ours = np.asarray(c.PIPELINES['filter'](pil, c.DEFENSE)).astype(float) / 255
        exact = c.butterworth(torch.from_numpy(np.asarray(pil).astype(float) / 255).permute(2, 0, 1)).permute(1, 2, 0).numpy()
        # The original truncates to 8 bits, so they agree to within one gray level.
        self.assertLess(np.abs(ours - np.clip(exact, 0, 1)).max(), 1.01 / 255)

    def test_defended_forward_is_the_real_pipeline(self):
        x = images(2)
        seen = {}

        class Spy(nn.Module):
            def __init__(self):
                super().__init__()
                self.p = nn.Parameter(torch.zeros(1), requires_grad=False)

            def forward(self, z):
                seen['z'] = z.detach().clone()
                return z.mean((2, 3))

        for surrogate in ('filter', 'identity'):
            net = c.Defended(Spy(), surrogate)
            net(x.clone().requires_grad_(True)).sum().backward()
            self.assertLess((seen['z'] - c.apply_pipeline(x)).abs().max().item(), 1e-5)

    def test_filter_surrogate_gradient(self):
        x = images(1).requires_grad_(True)
        weight = torch.rand(1, 3, 224, 224, generator=torch.Generator().manual_seed(1))

        class Dot(nn.Module):
            def forward(self, z):
                return (z * weight).sum((1, 2, 3))

        c.Defended(Dot(), 'filter')(x).sum().backward()
        expected = c.butterworth(weight)  # The filter is real and symmetric, so its adjoint is itself.
        self.assertLess((x.grad - expected).abs().max().item(), 1e-4)

    def test_identity_surrogate_gradient(self):
        x = images(1).requires_grad_(True)
        weight = torch.rand(1, 3, 224, 224)

        class Dot(nn.Module):
            def forward(self, z):
                return (z * weight).sum((1, 2, 3))

        c.Defended(Dot(), 'identity')(x).sum().backward()
        self.assertLess((x.grad - weight).abs().max().item(), 1e-6)

    def test_attacks_stay_in_bounds_and_break_a_known_boundary(self):
        net = Linear()
        x = torch.full((6, 3, 8, 8), 0.51)
        y = torch.ones(6, dtype=torch.long)
        eps = 0.03
        for adv in (c.fgsm(net, x, y, eps, 4), c.ifgsm(net, x, y, eps, 4), c.pgd_final(net, x, y, eps, 4, 20, eps / 4), c.pgd_break(net, x, y, eps, 4, 20, eps / 4, 2)):
            c.check_bounds(adv, x, eps)
            self.assertTrue(c.predict(net, adv, 4).ne(y).all())

    def test_pgd_break_keeps_already_wrong_images_clean(self):
        net = Linear()
        x = torch.cat([torch.full((2, 3, 8, 8), 0.40), torch.full((2, 3, 8, 8), 0.60)])
        y = torch.ones(4, dtype=torch.long)
        adv = c.pgd_break(net, x, y, 0.02, 4, 10, 0.005, 1)
        self.assertTrue(torch.equal(adv[:2], x[:2]))
        self.assertTrue(c.predict(net, adv[2:], 4).eq(y[2:]).all())  # 0.02 cannot cross a 0.10 margin.

    def test_bound_check_rejects_violation(self):
        x = torch.full((1, 3, 4, 4), 0.5)
        with self.assertRaises(ValueError):
            c.check_bounds(x + 0.1, x, 0.05)

    def test_pgd_break_respects_projection(self):
        net = Linear()
        x = torch.full((2, 3, 8, 8), 0.505)
        y = torch.ones(2, dtype=torch.long)
        adv = c.pgd_break(net, x, y, 0.02, 2, 10, 0.005, 1, project=lambda d: d * 0)
        self.assertTrue(torch.equal(adv, x))


if __name__ == '__main__':
    unittest.main()
