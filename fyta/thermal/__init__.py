"""FYTA's board thermal model.

* :mod:`fyta.thermal.air` - air properties at 1 atm (sourced table).
* :mod:`fyta.thermal.convection` - natural / forced convection correlations
  and the linearised radiation coefficient.
* :mod:`fyta.thermal.materials` - the sourced material library.
* :mod:`fyta.thermal.mesh` - one triangle mesh, conforming to every copper
  layer's edges, shared by all layers.
* :mod:`fyta.thermal.fem` - the layered P1 finite-element model, its
  assembly and the steady-state solve (with the convection / radiation
  iteration).
* :mod:`fyta.thermal.build` - a :class:`~fyta.thermal.fem.ThermalModel`
  from an imported board, its copper and the user's settings.
* :mod:`fyta.thermal.closed_form` - closed-form solutions the model is
  validated against (docs/validation.md).
* :mod:`fyta.thermal.fypa_grid` - FYPA's finite-difference board grid,
  copied as the cross-check.
"""
