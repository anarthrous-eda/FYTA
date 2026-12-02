#!/usr/bin/env python3
"""HETA launcher shim.

The implementation lives in the :mod:`heta` package; see ``heta/cli.py``.
This shim stays at the repository root so ``python HETA.py <subcommand> ...``
and a later PyInstaller build have one fixed entry point, as FYPA.py does.
"""
import sys

if __name__ == "__main__":
    # Required on Windows when frozen with PyInstaller: worker processes
    # started with 'spawn' would otherwise re-enter main(). No-op in a dev
    # checkout and on POSIX.
    import multiprocessing

    multiprocessing.freeze_support()

    from heta.cli import main

    sys.exit(main())
