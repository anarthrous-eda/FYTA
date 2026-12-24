"""The heatmap colour schemes and their lookup tables.

FYTA thermal is the default for the interactive board and the report palette.
"""
from __future__ import annotations

import matplotlib
import numpy as np

THERMAL_STOPS: tuple[str, ...] = ("#1b2a8c", "#00a6d6", "#ffe14d", "#ff7a1a", "#e8261b")
THERMAL_CMAP = "fyta_thermal"
#: The scheme the interactive board starts with.
BOARD_CMAP = THERMAL_CMAP
_RAMPS = {
    THERMAL_CMAP: THERMAL_STOPS,
    "bench_ember": ("#13224d", "#3449a5", "#643ea0", "#a0398a", "#d9405d",
                    "#f76836", "#ffab3f", "#ffe277", "#fff8db"),
    "bench_lagoon": ("#092c3a", "#075874", "#078a99", "#2eb5a4", "#91d581", "#fff68b"),
}


def _register() -> None:
    from matplotlib.colors import LinearSegmentedColormap
    for name, stops in _RAMPS.items():
        cmap = LinearSegmentedColormap.from_list(name, list(stops), N=256)
        matplotlib.colormaps.register(cmap, name=name, force=True)


_register()

#: ``(display name, matplotlib name)`` for the colour-scale menu; index 0 is
#: the default.
HEATMAP_COLORMAPS: tuple[tuple[str, str], ...] = (
    ("FYTA thermal", THERMAL_CMAP),
    ("Ember", "bench_ember"),
    ("Lagoon", "bench_lagoon"),
    ("Inferno", "inferno"),
    ("Turbo", "turbo"),
    ("Viridis", "viridis"),
    ("Grayscale", "gray"),
    # Diverging, for a scenario's change from the design (white = no change).
    ("Blue-red (change)", "RdBu_r"),
)


def cmap_lut(name: str = THERMAL_CMAP) -> np.ndarray:
    """A (256, 4) uint8 RGBA table of *name* for the GL viewer."""
    samples = matplotlib.colormaps[name](np.linspace(0.0, 1.0, 256))
    return (samples * 255.0).astype(np.uint8)
