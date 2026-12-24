"""CPU checks for the data contracts used by the lecture notebooks."""

from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from genai_lecture.mnist import load_mnist
from genai_lecture.plotting import show_image_grid
from genai_lecture.ring import ring_splits, sample_ring
from genai_lecture.transforms import (
    binary_pixels, constrained_logit, dequantize_pixels, glow_preprocess,
    inverse_glow, shifted_tokens, signed_to_unit, tokens_to_images, unit_pixels, unit_to_signed,
)


class DatasetTests(unittest.TestCase):
    def test_ring_split_seeds(self):
        state = torch.get_rng_state()
        train, test = ring_splits(seed=7, n_train=32, n_test=32)
        for split, seed in [(train, 7), (test, 8)]:
            points, labels = split
            self.assertEqual(points.shape, (32, 2))
            self.assertTrue(((0 <= labels) & (labels < 8)).all())
            for actual, expected in zip(split, sample_ring(32, seed=seed)):
                self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(torch.equal(train[0], test[0]))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_cached_mnist_needs_no_download(self):
        root = Path(__file__).resolve().parents[1] / "notebooks/data/mnist"
        with patch("genai_lecture.mnist.urlretrieve", side_effect=AssertionError("cache miss")):
            splits = load_mnist(root)
        for (images, labels), count in zip(splits, (60_000, 10_000)):
            self.assertEqual(images.shape, (count, 1, 28, 28))
            self.assertEqual(images.dtype, torch.uint8)
            self.assertEqual(labels.shape, (count,))
            self.assertEqual(labels.dtype, torch.long)
            self.assertEqual(set(labels.unique().tolist()), set(range(10)))
        self.assertEqual(splits[0][1][:4].tolist(), [5, 0, 4, 1])

    def test_scaling_and_raster_order(self):
        raw = torch.arange(784).remainder(256).to(torch.uint8).reshape(1, 1, 28, 28)
        unit = unit_pixels(raw)
        torch.testing.assert_close(signed_to_unit(unit_to_signed(unit)), raw.float() / 255)
        binary = binary_pixels(unit, stochastic=False)
        inputs, targets = shifted_tokens(binary)
        self.assertEqual(inputs[0, 0].item(), 2)
        self.assertTrue(torch.equal(inputs[:, 1:], targets[:, :-1]))
        self.assertTrue(torch.equal(targets, (raw >= 128).flatten(1).long()))
        self.assertTrue(torch.equal(tokens_to_images(targets), binary))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            expected = torch.bernoulli(unit)
            torch.manual_seed(7)
            self.assertTrue(torch.equal(binary_pixels(unit, stochastic=True), expected))

    def test_glow_bins_jacobian_and_inverse(self):
        raw = torch.tensor([0, 127, 128, 255], dtype=torch.uint8).reshape(2, 1, 1, 2)
        rng = torch.Generator().manual_seed(7)
        jittered = dequantize_pixels(raw, generator=rng) * 256
        self.assertTrue(((jittered >= raw.float()) & (jittered < raw.float() + 1)).all())
        midpoint = (raw.float() + 0.5) / 256
        alpha = 1e-4
        y, ld = glow_preprocess(raw, dequantize=False, alpha=alpha)
        torch.testing.assert_close(inverse_glow(y, alpha=alpha), midpoint)
        # Check the per-image log-Jacobian independently via a derivative of the transform.
        probe = midpoint.double().requires_grad_()
        logits, _ = constrained_logit(probe, alpha=alpha)
        derivative, = torch.autograd.grad(logits.sum(), probe)
        torch.testing.assert_close(ld.double(), derivative.log().flatten(1).sum(1), atol=1e-4, rtol=0)
        self.assertTrue(torch.isfinite(y).all())

    def test_signed_grid_renders_fractional_pixels_without_rescaling(self):
        pixels = torch.tensor([[[-0.5, 0.25]], [[0.75, -0.75]]])
        with patch.object(plt, "show"):
            show_image_grid(pixels, nrow=2, value_range=(-1, 1))
        self.addCleanup(plt.close, plt.gcf())
        image = plt.gca().images[0]
        self.assertEqual(image.get_clim(), (-1, 1))
        self.assertEqual(image.get_array().tolist(), [[-0.5, 0.25, -1.0, 0.75, -0.75]])
