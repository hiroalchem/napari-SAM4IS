"""Guards for napari behaviour the plugin depends on."""

import importlib

import numpy as np
from napari.layers import Shapes

import napari_sam4is  # noqa: F401  (applies any import-time patches)


def _blob(rng, center, n=30, radius=20):
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = radius * (1 + 0.1 * rng.normal(size=n))
    return np.c_[center + r * np.sin(angle), center + r * np.cos(angle)]


def test_inserting_vertices_keeps_mesh_indices_in_range():
    """napari 0.6.x left triangles pointing past the last vertex.

    Drawing then failed with "index N is out of bounds for axis 0 with
    size N" (napari/napari#8543, fixed in 0.7.0).
    """
    for seed in range(20):
        rng = np.random.default_rng(seed)
        layer = Shapes()
        layer.add_polygons([_blob(rng, 60 * i + 60) for i in range(5)])
        for _ in range(10):
            i = int(rng.integers(5))
            data = layer.data[i].copy()
            j = int(rng.integers(len(data)))
            vertex = data[j] + rng.normal(size=2) * 3
            layer._data_view.edit(i, np.insert(data, j, vertex, axis=0))
            mesh = layer._data_view._mesh
            assert mesh.triangles.max() < len(mesh.vertices)


def test_selection_uses_napari_own_setter():
    """The plugin must not replace napari's selection handling."""
    assert Shapes.selected_data.fset.__module__ == Shapes.__module__


def test_japanese_glyphs_come_from_the_bundled_font():
    """vispy's default font has no Japanese glyphs."""
    load_glyph = importlib.import_module("vispy.visuals.text.text")._load_glyph
    font = {"size": 32, "bold": False, "italic": False}
    default, bundled = {}, {}
    load_glyph({**font, "face": "OpenSans"}, "細", default)
    load_glyph({**font, "face": "NotoSansJP"}, "細", bundled)
    np.testing.assert_array_equal(
        default["細"]["bitmap"], bundled["細"]["bitmap"]
    )
    assert default["細"]["bitmap"].any()
