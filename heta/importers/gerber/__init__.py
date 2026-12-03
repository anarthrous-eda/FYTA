# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/gerber/__init__.py at
# commit e37b443, for HETA's modules. AGPL-3.0-or-later; see NOTICE.
"""Gerber + Excellon import path.

Submodules:

* :mod:`heta.importers.gerber.extract`    - FYPA's converter of a set of
  Gerber + Excellon files into an :class:`ExtractedProject` (copper, drills,
  outline, stackup).
* :mod:`heta.importers.gerber.attributes` - HETA: Gerber X2 / X3 attributes
  (file functions, nets, component pads and pins, X3 component layers).
* :mod:`heta.importers.gerber.jobfile`    - HETA: the Gerber job file
  (``.gbrjob``): file functions and the material stackup.
* :mod:`heta.importers.gerber.design`     - HETA: the Gerber design file (a
  ``.heta`` that is the design), classification, mapping rules, and the
  cached extract.
* :mod:`heta.importers.gerber.loader`     - reading a Gerber design.

The import dialogs are in :mod:`heta.viewer.gerber_import`.
"""
from heta.importers.gerber.design import (
    SOURCE_KIND,
    create_gerber_design,
    extract_gerber_design,
)
from heta.importers.gerber.loader import load_gerber_design

__all__ = ["SOURCE_KIND", "create_gerber_design", "extract_gerber_design",
           "load_gerber_design"]
