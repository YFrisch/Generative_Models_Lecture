"""The equally weighted, two-dimensional Gaussian mixture used throughout the course."""

import torch


def ring_centers(n_modes=8, radius=4.0):
    angles = 2 * torch.pi * torch.arange(n_modes) / n_modes
    return radius * torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)


def sample_ring(n_samples, n_modes=8, radius=4.0, std=0.30, seed=0):
    """Return points and visualization-only component IDs, without changing global RNG state."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(n_modes, (n_samples,), generator=generator)
    centers = ring_centers(n_modes, radius)[labels]
    return centers + std * torch.randn(n_samples, 2, generator=generator), labels


def ring_splits(*, seed, n_train=8_000, n_test=2_000, n_modes=8, radius=4.0, std=0.30):
    """Draw independent (points, labels) pairs for training and held-out comparisons."""
    return (
        sample_ring(n_train, n_modes, radius, std, seed),
        sample_ring(n_test, n_modes, radius, std, seed + 1),
    )
