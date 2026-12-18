"""Board Features geometry (fyta/viewer/features.py)."""
from __future__ import annotations

import numpy as np

from fyta.viewer.features import (
    BOTH,
    BOTTOM,
    FEATURE_ROWS,
    TOP,
    build_features,
    load_or_build_features,
)


def test_rows_have_component_outline_not_components():
    keys = [k for k, _label, _sides in FEATURE_ROWS]
    assert "components" not in keys
    assert keys[:4] == ["pads", "silkscreen", "soldermask", "designators"]
    assert keys[-1] == "component_outline"


def test_internal_test_design_features(internal_test_design):
    f = build_features(internal_test_design)
    top = f.meshes[("pads", TOP)]
    bottom = f.meshes[("pads", BOTTOM)]
    assert top.n_items > 0 and bottom.n_items > 0
    # Solid triangles come in vertex triples, wire segments in pairs.
    assert len(top.tris) % 3 == 0 and len(top.tris) > 0
    assert len(top.edges) % 2 == 0 and len(top.edges) > 0
    assert ("npth", BOTH) in f.meshes
    assert f.has("pads") and f.has("designators")
    des = [t for t in f.texts if t.key == "designators"]
    assert des and all(t.side in (TOP, BOTTOM) for t in des)


def test_kicad_features(kicad_internal_test_design):
    f = build_features(kicad_internal_test_design)
    assert f.meshes[("pads", TOP)].n_items > 0
    assert not f.has("silkscreen")


def test_features_cache_round_trip(internal_test_design, tmp_path):
    first = load_or_build_features(internal_test_design, tmp_path)
    assert (tmp_path / "features.pkl").is_file()
    again = load_or_build_features(internal_test_design, tmp_path)
    a, b = first.meshes[("pads", TOP)], again.meshes[("pads", TOP)]
    assert np.array_equal(a.tris, b.tris)
    assert len(again.texts) == len(first.texts)
