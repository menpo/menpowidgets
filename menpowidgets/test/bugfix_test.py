"""Regression tests for bugs found while typing the package."""

from __future__ import annotations

import re

import IPython.display
import numpy as np
import pytest

import menpo.io as mio
import menpowidgets as mw
from menpowidgets.options import LandmarkOptionsWidget
from menpowidgets.test.helpers import walk


@pytest.fixture
def shown(monkeypatch):
    widgets = []
    monkeypatch.setattr(IPython.display, "display", lambda *a, **k: widgets.extend(a))
    return widgets


def _patches():
    image = mio.import_builtin_asset.takeo_ppm().as_greyscale()
    patches = image.extract_patches_around_landmarks(
        "PTS", patch_shape=(9, 9), as_single_array=True
    )
    return patches, image.landmarks["PTS"]


def test_plot_graph_border_is_valid_css(shown):
    mw.plot_graph([1, 2, 3], [[1, 2, 3]], legend_entries=["a"])
    borders = [w.layout.border for w in walk(shown[-1]) if w.layout.border]
    assert any(b.startswith("2px solid") for b in borders)
    assert all(re.fullmatch(r"\d+px solid( #[0-9A-Fa-f]{6})?", b) for b in borders)


def test_landmark_defaults_use_the_labels_of_the_first_group():
    wid = LandmarkOptionsWidget(
        group_keys=["a", "b"],
        labels_keys=[["x", "y", "z"], ["u"]],
        type="2D",
    )
    defaults = wid.get_default_options(["a", "b"], [["x", "y", "z"], ["u"]])
    # one line colour per label of the first group, not one per group
    assert len(defaults["lines"]["line_colour"]) == 3


def test_visualize_patches_leaves_the_callers_lists_alone(shown):
    patches, centres = _patches()
    patch_list, centre_list = [patches, patches], [centres]
    mw.visualize_patches(patch_list, centre_list)
    assert len(centre_list) == 1
    assert all(isinstance(p, np.ndarray) for p in patch_list)
    assert patch_list[0] is patches
