"""Reference figures shared by the dataset and model notebooks."""

import math

import matplotlib.pyplot as plt


def plot_ring(points, labels, *, ax=None, title="Training data: eight Gaussian modes"):
    """Color a reference scatter by generating component; keep x and y to scale."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(*points.detach().cpu().T, c=labels.detach().cpu(), cmap="hsv", s=8, alpha=0.45)
    ax.set(title=title, xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
    return ax


def show_image_grid(images, nrow=10, title=None, *, value_range):
    """Display NHW or single-channel NCHW tensors with a fixed, explicit intensity scale."""
    images = images.detach().cpu()
    if images.ndim == 4 and images.shape[1] == 1:
        images = images[:, 0]
    if images.ndim != 3 or not len(images) or nrow < 1:
        raise ValueError("Expected a nonempty batch of grayscale images and nrow >= 1")
    n, h, w = images.shape
    rows = math.ceil(n / nrow)
    low, high = value_range
    # Preserve the white separators of unit-range figures and black ones of signed grids.
    canvas = images.new_full((rows * (h + 1) - 1, nrow * (w + 1) - 1), low if low < 0 else high)
    for i, image in enumerate(images):
        row, col = divmod(i, nrow)
        y, x = row * (h + 1), col * (w + 1)
        canvas[y:y + h, x:x + w] = image
    fig, ax = plt.subplots(figsize=(nrow, rows))
    ax.imshow(canvas.numpy(), cmap="gray", vmin=low, vmax=high)
    ax.axis("off")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    plt.show()
