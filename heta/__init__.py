"""HETA - Hotspot & Electro-Thermal Analyser.

Thermal analysis for Altium and KiCad PCB designs: a layered finite-element
model of the board's copper and laminate, convection and radiation from its
faces, and the parts' power. The command-line entry point is
:func:`heta.cli.main`, run through the ``HETA.py`` launcher at the repository
root.
"""
#: The release version. Source checkouts say 0.0.0; the release workflow
#: (.github/workflows/release.yml) stamps the tag here before building.
__version__ = "0.0.0"

import os as _os  # noqa: E402

# One BLAS thread unless the user sets otherwise, as TYSA. OpenBLAS's default
# thread pool spends far longer coordinating than working on small dense
# solves (TYSA measured 64 solves of 111 x 111: 11 s with 16 threads, 0.06 s
# with one). It must be set before numpy is first imported, which importing
# this package does not do. MKL (PARDISO, the board solve) is left alone.
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
