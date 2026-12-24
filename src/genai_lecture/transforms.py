"""Explicit MNIST representations. All transforms retain the input tensor's device."""

import math

import torch


def unit_pixels(byte_images):
    """8-bit intensities → floating point [0, 1]."""
    return byte_images.float() / 255


def unit_to_signed(images):
    """Unit intensities → the [-1, 1] scale used by GAN and diffusion."""
    return images * 2 - 1


def signed_to_unit(images):
    """Map signed intensities back to the unit scale for display or comparison."""
    return (images + 1) / 2


def binary_pixels(unit_images, *, stochastic):
    """Draw Bernoulli pixels during training; threshold at 0.5 for fixed evaluation."""
    return torch.bernoulli(unit_images) if stochastic else (unit_images >= 0.5).float()


def shifted_tokens(binary_images):
    """Return teacher-forcing inputs (BOS=2, then prefix) and raster-order targets."""
    targets = binary_images.flatten(1).long()
    bos = torch.full_like(targets[:, :1], 2)
    return torch.cat([bos, targets[:, :-1]], dim=1), targets


def tokens_to_images(tokens):
    """Reassemble a batch of 784 raster-order pixels or probabilities for display."""
    return tokens.reshape(-1, 1, 28, 28).float()


def dequantize_pixels(byte_images, *, stochastic=True, generator=None):
    """Choose a uniform point in each byte's 1/256 bin, or its midpoint for probes."""
    if byte_images.dtype != torch.uint8:
        raise TypeError("Glow expects 8-bit pixels, not normalized intensities")
    if stochastic:
        noise = torch.rand(
            byte_images.shape, dtype=torch.float32, device=byte_images.device, generator=generator
        )
    else:
        noise = 0.5
    return (byte_images.float() + noise) / 256


def constrained_logit(unit_images, *, alpha=1e-5):
    """Transform dequantized pixels to logits; sum log|dy/dx| per image, not per batch."""
    constrained = alpha + (1 - 2 * alpha) * unit_images
    log_x, log_one_minus_x = torch.log(constrained), torch.log1p(-constrained)
    log_det = math.log(1 - 2 * alpha) - log_x - log_one_minus_x
    return log_x - log_one_minus_x, log_det.flatten(1).sum(1)


def glow_preprocess(byte_images, dequantize=True, *, alpha=1e-5):
    """Raw bytes → real-valued flow inputs and log-Jacobian (excludes bin-width correction)."""
    return constrained_logit(dequantize_pixels(byte_images, stochastic=dequantize), alpha=alpha)


def inverse_glow(logits, *, alpha=1e-5):
    """Undo the constrained logit for display; return unit intensities, not integer bins."""
    return ((torch.sigmoid(logits) - alpha) / (1 - 2 * alpha)).clamp(0, 1)
