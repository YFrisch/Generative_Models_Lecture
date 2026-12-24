# Generative Models from First Principles

This repository is a notebook-based introduction to five major generative-model families: variational autoencoders (VAEs), normalizing flows (NFs), autoregressive models (AMs), generative adversarial networks (GANs), and diffusion models (DMs). Each family is first made visible on the same two-dimensional "Ring of Gaussians" (RoG) experiment and then scaled to MNIST. The later notebooks deepen diffusion sampling and conditioning before a final theory synthesis activity.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diffusion_rog_forward-dark-mode.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/diffusion_rog_forward-light-mode.png">
  <img alt="Diffusion Ring-of-Gaussians Forward Example" src="assets/diffusion_rog_forward-light-mode.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diffusion_rog_reverse-dark-mode.gif">
  <source media="(prefers-color-scheme: light)" srcset="assets/diffusion_rog_reverse-light-mode.gif">
  <img alt="Diffusion Ring-of-Gaussians Reverse Example" src="assets/diffusion_rog_reverse-light-mode.gif" width="100%">
</picture>

## Intended audience

The material targets advanced undergraduate or graduate students, engineers, and researchers who already know basic machine learning and want to connect generative-model equations to compact PyTorch implementations. The notebooks favor inspectable, from-scratch components over framework abstractions and production-scale performance.

## How to use this material

For the most educational value, run the notebooks step by step in a Jupyter environment rather than only reading the rendered notebooks on GitHub. Executing the cells interactively makes it easier to inspect intermediate results, experiment with the code, connect each implementation step to the theory, and answer the self-check questions and exercises without spoilers.

## Prerequisites

You should already be comfortable with:

- Python functions, classes, loops, and array indexing;
- NumPy-style tensor operations and basic PyTorch training loops;
- probability concepts including densities, conditional probability, expectation, Gaussian distributions, and KL divergence;
- multivariable calculus, gradients, the chain rule, and Jacobians;
- basic neural-network ideas such as backpropagation, convolution, normalization, and train/validation evaluation;
- reading mathematical notation. Familiarity with maximum likelihood and variational inference is helpful but not required.

Use Python 3.10 - 3.13. A CUDA-capable GPU is optional for the RoG notebooks, but highly recommended for training the bigger MNIST models. CPU execution remains useful for reading, shape checks, and demonstrations from pretrained checkpoints.

## Setup and launch from the repository root

The python project environment is specified in `pyproject.toml`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
jupyter lab --notebook-dir=notebooks
```

Run these commands within the repository root. Setting the Jupyter notebook directory to `notebooks/` keeps the notebooks' relative `data/` and `checkpoints/` paths aligned. Open notebooks through the Jupyter file browser and use **Kernel > Restart Kernel and Run All Cells** for a full run.

To install only runtime dependencies, you can use `python -m pip install -e .`. PyTorch's default wheel is suitable for CPU use on supported platforms. For a particular CUDA runtime, you should first install the matching PyTorch build using the official [PyTorch selector](https://pytorch.org/get-started/locally/), then install this project with the above commands.

The editable install also makes the [shared dataset and plotting package](src/genai_lecture/) available to the notebook kernel. Each introduction is a lesson, not a setup step: model notebooks load their own splits and explicitly select their [input transforms](src/genai_lecture/transforms.py).

## Recommended sequence

Follow the numbered order on a first pass:

1. [Meet the ring of Gaussians](notebooks/01_dataset_ring_of_gaussians.ipynb)
2. [VAE on a ring of Gaussians](notebooks/02_vae_ring_of_gaussians.ipynb)
3. [Normalizing flow on a ring of Gaussians](notebooks/03_normalizing_flow_ring_of_gaussians.ipynb)
4. [Autoregressive density model on a ring of Gaussians](notebooks/04_autoregressive_ring_of_gaussians.ipynb)
5. [GAN on a ring of Gaussians](notebooks/05_gan_ring_of_gaussians.ipynb)
6. [Diffusion model on a ring of Gaussians](notebooks/06_diffusion_ring_of_gaussians.ipynb)
7. [Meet MNIST](notebooks/07_dataset_mnist.ipynb)
8. [Convolutional VAE on MNIST](notebooks/08_vae_mnist.ipynb)
9. [Multiscale Glow on MNIST](notebooks/09_normalizing_flow_mnist.ipynb)
10. [Autoregressive image Transformer on MNIST](notebooks/10_autoregressive_mnist.ipynb)
11. [Spectral-normalized ResNet GAN on MNIST](notebooks/11_gan_mnist.ipynb)
12. [DDPM on MNIST](notebooks/12_diffusion_mnist.ipynb)
13. [Diffusion samplers on MNIST](notebooks/13_diffusion_sampling_mnist.ipynb)
14. [Conditional diffusion with classifier-free guidance](notebooks/14_diffusion_conditional_mnist.ipynb)
15. [Compare generative models](notebooks/15_compare_generative_models.ipynb)

For a shorter conceptual path, start with notebooks 01–06, inspect the MNIST data in 07 and the image models in 08–14, and finish with notebook 15. Notebook 13 uses notebook 12’s denoiser; notebook 14 uses a separate conditional checkpoint.

## Course map

| Phase | Notebooks | Guiding questions | Main artifacts |
| --- | --- | --- | --- |
| Shared 2D laboratory | [01: dataset](notebooks/01_dataset_ring_of_gaussians.ipynb), [02](notebooks/02_vae_ring_of_gaussians.ipynb), [03](notebooks/03_normalizing_flow_ring_of_gaussians.ipynb), [04](notebooks/04_autoregressive_ring_of_gaussians.ipynb), [05](notebooks/05_gan_ring_of_gaussians.ipynb), [06](notebooks/06_diffusion_ring_of_gaussians.ipynb) | What objective does each family optimize? What does it make easy or difficult? How does each model cover the eight RoG modes? | Density plots, latent geometry, decision surfaces, reverse trajectories, and shared sample diagnostics |
| Scale to images | [07: dataset](notebooks/07_dataset_mnist.ipynb), [08](notebooks/08_vae_mnist.ipynb), [09](notebooks/09_normalizing_flow_mnist.ipynb), [10](notebooks/10_autoregressive_mnist.ipynb), [11](notebooks/11_gan_mnist.ipynb), [12](notebooks/12_diffusion_mnist.ipynb) | Which ideas survive the transition to image data? Which architectural and computational trade-offs appear? | Convolutional VAE, Glow, causal image Transformer, ResNet GAN, and U-Net DDPM checkpoints |
| Diffusion extensions | [13](notebooks/13_diffusion_sampling_mnist.ipynb), [14](notebooks/14_diffusion_conditional_mnist.ipynb) | How much does the sampler matter when the denoiser is fixed? How does guidance trade diversity for condition adherence? | DDPM/DDIM/DPM-Solver++ comparison and classifier-free guidance sweep |
| Synthesis | [15](notebooks/15_compare_generative_models.ipynb) | How should model choice follow the task, constraints, and evaluation evidence? | Retrieval practice, comparison matrix, scenarios, metric critique, and your exit ticket |

## Runtime, hardware, and checkpoint guide

The runtimes can of course vary with hardware, PyTorch version, rendering, and whether outputs are (re-)generated. “Load” assumes the tracked checkpoint is available and the notebook's `RUN_MODE` is set to `"lecture"` where applicable.

| # | Notebook | Typical full-run cost | Practical hardware | Checkpoint/data behavior |
| ---: | --- | --- | --- | --- |
| 01 | [Ring dataset](notebooks/01_dataset_ring_of_gaussians.ipynb) | Short | CPU | Samples and plots the mixture. No training or checkpoint. |
| 02 | [VAE, ring](notebooks/02_vae_ring_of_gaussians.ipynb) | Short: usually under a few minutes | CPU is sufficient, GPU is optional | Trains in memory. No checkpoint. |
| 03 | [Flow, ring](notebooks/03_normalizing_flow_ring_of_gaussians.ipynb) | Short: usually under a few minutes | CPU is sufficient, GPU is optional | Trains in memory. No checkpoint. |
| 04 | [Autoregressive, ring](notebooks/04_autoregressive_ring_of_gaussians.ipynb) | Short: usually under a few minutes | CPU is sufficient, GPU is optional | Trains in memory. No checkpoint. |
| 05 | [GAN, ring](notebooks/05_gan_ring_of_gaussians.ipynb) | Short: usually under a few minutes | CPU is sufficient, GPU is optional | Trains in memory. No checkpoint. |
| 06 | [Diffusion, ring](notebooks/06_diffusion_ring_of_gaussians.ipynb) | Short: usually under a few minutes | CPU works. GPU improves the speed of reverse-process visualizations. | Trains in memory. No checkpoint. |
| 07 | [MNIST dataset](notebooks/07_dataset_mnist.ipynb) | Short | CPU | Inspects cached digit images and pixel representations. No training or checkpoint. |
| 08 | [VAE, MNIST](notebooks/08_vae_mnist.ipynb) | Moderate: on GPU about 1 minute | A GPU is recommended. CPU is feasible but slower. | Trains each full run and uses cached MNIST files. |
| 09 | [Glow, MNIST](notebooks/09_normalizing_flow_mnist.ipynb) | Long if retrained, short when loading. | GPU is strongly recommended. Use CPU mainly for inspection. | The notebook defaults to `RUN_MODE="lecture"`, which loads a pretrained `glow_mnist.pt`. Use `RUN_MODE="full"` to retrain. |
| 10 | [Image Transformer, MNIST](notebooks/10_autoregressive_mnist.ipynb) | Long if retrained. Sampling is sequential even with a pretrained model. | GPU is strongly recommended. Generation remains noticeably slower. | The notebook defaults to `RUN_MODE="lecture"`, which loads `image_transformer_mnist.pt`. Use `RUN_MODE="full"` to retrain. |
| 11 | [ResNet GAN, MNIST](notebooks/11_gan_mnist.ipynb) | Long if retrained. One-pass sampling is fast. | A GPU is strongly recommended | The notebook defaults to `RUN_MODE="lecture"`, which loads `resnet_gan_mnist.pt`. Use `RUN_MODE="full"` to retrain. |
| 12 | [DDPM, MNIST](notebooks/12_diffusion_mnist.ipynb) | Moderate/long due to iterative sampling | GPU is strongly recommended | Defaults to `RUN_MODE="lecture"`, which loads `ddpm_mnist.pt`. Use `RUN_MODE="full"` to retrain. |
| 13 | [Diffusion sampling, MNIST](notebooks/13_diffusion_sampling_mnist.ipynb) | Moderate: no denoiser training, but multiple sampler sweeps. | GPU is recommended. CPU can be slow for the repeated reverse steps. | Requires `ddpm_mnist.pt`. Can use or create `mnist_evaluator.pt` |
| 14 | [Conditional diffusion, MNIST](notebooks/14_diffusion_conditional_mnist.ipynb) | Moderate/long due to iterative sampling | A GPU is strongly recommended | Defaults to `RUN_MODE="lecture"`, which loads the separate conditional `ddpm_mnist_cfg.pt` checkpoint. Use `RUN_MODE="full"` to retrain. |
| 15 | [Synthesis activity](notebooks/15_compare_generative_models.ipynb) | Only roughly 30 - 60 minutes of reading and discussion :) | Any machine. No accelerator is needed. | No data, checkpoint, training, or expensive execution. |

## Model families at a glance

How does each family generate a sample, and can it compute the sample’s likelihood directly?

Click a family to expand for its training objective and practical trade-offs.

<details>
<summary> <b>Variational autoencoder (VAE)</b> — Decodes a latent draw in one pass. Its training objective gives a lower bound on log likelihood, not an exact value.</summary>

- **Training:** Maximize the evidence lower bound (ELBO): expected reconstruction log likelihood minus the KL divergence from the approximate posterior to the prior. Examples and latent dimensions can be processed in parallel.
- **Reconstruction or inversion:** Encoding and then decoding an input gives a fast, approximate reconstruction, not an exact inverse.
- **Strengths:** Training is usually stable. The latent space supports interpolation, and sampling is fast.
- **Common pitfalls:** The decoder may ignore the latent code (posterior collapse), or encoded data may not match the prior. Simple output distributions can produce overly smooth reconstructions.

</details>
<br>

<details>
<summary><b>Normalizing flow (NF)</b> — Transforms a noise draw through invertible layers. The continuous model has an exact density.</summary>

- **Training:** Maximize the exact continuous-data likelihood using the change-of-variables formula. For dequantized images, that density describes the continuous representation, not the original discrete pixels.
- **Reconstruction or inversion:** The same layers map data to noise and back, recovering the input up to numerical precision.
- **Strengths:** Flows provide exact density scores and direct access to latent codes. Coupling layers process many dimensions in parallel during training and sampling, and sampling temperature is adjustable.
- **Common pitfalls:** Invertibility constrains layer design and dimensionality. Jacobian calculations can be expensive in compute and memory, and high density need not mean high perceptual quality.

</details>
<br>

<details>
<summary><b>Autoregressive model (AM)</b> — Generates one value at a time. Multiplying the conditional probabilities or densities gives an exact likelihood.</summary>

- **Training:** Maximize the sum of conditional log probabilities or log densities for a chosen ordering. With the true preceding values available during training, a causal Transformer can score all positions in parallel.
- **Reconstruction or inversion:** There is no compact latent inverse by default. Instead, the model can score a complete example or generate a continuation from a prefix.
- **Strengths:** Flexible conditional distributions give strong density estimates while keeping the joint distribution normalized.
- **Common pitfalls:** Separate samples can be generated in parallel, but each must be built in order. Early errors can propagate, the ordering matters, and full self-attention has quadratic cost in sequence length.

</details>
<br>

<details>
<summary><b>Generative adversarial network (GAN)</b> — Turns noise into a sample in one generator pass. It does not provide an explicit likelihood.</summary>

- **Training:** Alternate updates to a discriminator that distinguishes real from generated examples and a generator that tries to fool it. Each update processes a minibatch in parallel.
- **Reconstruction or inversion:** The generator has no native inverse. Reconstructing an input requires an added encoder or a search for a suitable latent code.
- **Strengths:** A single generator pass can produce a batch of sharp samples without specifying a data likelihood.
- **Common pitfalls:** The two networks can destabilize each other. A generator can miss entire modes even when individual samples look convincing, and there is no likelihood score to check coverage.

</details>
<br>

<details>
<summary><b>Denoising Diffusion model (DDM)</b> — Denoises a noise draw over successive steps. Standard formulations do not directly provide an exact likelihood.</summary>

- **Training:** Learn to denoise at independently sampled noise levels, so examples at different levels can train together. The noise-prediction objective is related to a variational bound; specialized likelihood estimators also exist.
- **Reconstruction or inversion:** The forward noising process is known, but reversing it does not guarantee recovery of the original input. Deterministic inversion methods are approximate and model-dependent.
- **Strengths:** A stable objective can yield both diverse and high-quality samples. Conditioning and guidance let the user steer generation.
- **Common pitfalls:** Samples in a batch can be denoised in parallel, but each denoising step depends on the previous one. Cost and quality depend on the schedule and solver; strong guidance can reduce diversity or amplify artifacts.

</details>
<br>

**Choosing a family:** Architecture and scale affect speed and quality within each family. Likelihood, perceptual quality, diversity, reconstruction, and control measure different things. Prioritize the ones your task needs.

## Data and checkpoint notes

- The compressed MNIST IDX files are tracked under `notebooks/data/mnist/`. The MNIST notebooks can also download missing files from the public source using Python's standard library.
- Teaching checkpoints are tracked under `notebooks/checkpoints/` so the computationally heavier MNIST notebooks can be demonstrated without retraining.
- The checkpoint-aware notebooks 09–12 and 14 default to `RUN_MODE="lecture"`, which derives `TRAIN=False` and then loads the tracked full checkpoint. You can set `RUN_MODE="full"` for full training or `RUN_MODE="smoke"` for a low-cost pipeline check that trains and writes a separate smoke checkpoint.
- Notebook 13 expects the unconditional checkpoint from notebook 12. Notebook 14 cannot reuse this checkpoint, because classifier-free guidance adds class embeddings and label dropout during training.
- PyTorch checkpoints use pickle-based serialization. Load only checkpoints from a trusted source. The notebooks use device mapping so GPU-produced checkpoints can be restored on CPU, subject to available memory.
- The checkpoints capture model states and training histories, but not a fully pinned OS or CUDA stack. Hence, minor numerical and visual differences across devices can be expected.
- Further, the notebooks expose random seeds, but GPU kernels and library versions can still impact bit-for-bit reproducibility.

## Validation for contributors

The optional development dependencies provide some notebook parsing and execution utilities. You can run cheap structural checks from the repository root without training models, e.g.:

```bash
python -m compileall -q src tests
python -m unittest discover -s tests
python -c "import pathlib, nbformat; [nbformat.read(path, as_version=4) for path in pathlib.Path('notebooks').glob('*.ipynb')]"
```

You should not use blanket “execute every notebook” validation in routine checks, since notebooks 09–14 may load large checkpoints, train for hours, or run many sampling steps. Validate expensive notebooks selectively and with their documented checkpoint settings.

## Contributing and license

Feedback, corrections, and contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution guidelines.

This project is available under the [MIT License](LICENSE).
