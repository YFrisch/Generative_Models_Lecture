"""Setup helpers preserve the choices exposed by the notebooks."""

import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import torch

from genai_lecture.plotting import configure_plotting
from genai_lecture.runtime import default_device, find_notebook_dir, seed_libraries


class SetupTests(unittest.TestCase):
    def test_theme_can_switch_back_to_light(self):
        with plt.rc_context():
            dark = configure_plotting("dark", figsize=(8, 5), grid=False)
            self.assertEqual(dark, ("#6cd2e8", "#f09a4b", "#e8eff9"))
            self.assertEqual(plt.rcParams["axes.facecolor"], "#111926")
            self.assertFalse(plt.rcParams["axes.grid"])
            light = configure_plotting("light", figsize=(6, 5), grid=True)
            self.assertEqual(light, ("black", "tab:orange", "black"))
            self.assertEqual(plt.rcParams["axes.facecolor"], plt.rcParamsDefault["axes.facecolor"])
            self.assertEqual(plt.rcParams["figure.figsize"], [6, 5])
            self.assertTrue(plt.rcParams["axes.grid"])
            self.assertEqual(plt.rcParams["grid.alpha"], 0.25)
            with self.assertRaises(ValueError):
                configure_plotting("unknown", figsize=(6, 5), grid=True)

    def test_seed_libraries_and_optional_python_seed(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        with torch.random.fork_rng(devices=[]), patch.object(torch.cuda, "manual_seed_all"):
            seed_libraries(7)
            first = (random.random(), np.random.rand(), torch.rand(1).item())
            seed_libraries(7)
            self.assertEqual(first, (random.random(), np.random.rand(), torch.rand(1).item()))
            state = random.getstate()
            seed_libraries(11, seed_python=False)
            self.assertEqual(random.getstate(), state)

    def test_device_selection(self):
        for available, name in [(True, "cuda"), (False, "cpu")]:
            with patch.object(torch.cuda, "is_available", return_value=available):
                self.assertEqual(default_device(), torch.device(name))

    def test_both_launch_directories_resolve_to_the_same_notebooks(self):
        cwd = Path.cwd()
        with TemporaryDirectory() as root:
            notebooks = Path(root) / "notebooks"
            notebooks.mkdir()
            try:
                for directory, expected in [(root, Path("notebooks")), (notebooks, Path("."))]:
                    os.chdir(directory)
                    self.assertEqual(find_notebook_dir(), expected)
                    self.assertEqual(find_notebook_dir().resolve(), notebooks.resolve())
            finally:
                os.chdir(cwd)
