# Copied from TYSA (github.com/anarthrous-eda/TYSA) tysa/importers/__init__.py at commit
# 4999f4b, with names changed for HETA. AGPL-3.0-or-later; see NOTICE.
"""Design import: Altium and KiCad files into one board record.

Both readers produce :class:`heta.importers.altium.extract.ExtractedProject`,
FYPA's typed board record, so the code here can later move into a package
shared with FYPA. The modules under this package are copies of FYPA's; see
the header of each file for its source and commit.

Entry point: :func:`heta.importers.altium.extract.extract_project`, which
sends KiCad paths to the KiCad reader.
"""
