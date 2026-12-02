"""HETA's board thermal model.

* :mod:`heta.thermal.air` - air properties at 1 atm (sourced table).
* :mod:`heta.thermal.convection` - natural / forced convection correlations
  and the linearised radiation coefficient.
* :mod:`heta.thermal.materials` - the sourced material library.
* :mod:`heta.thermal.mesh` - one triangle mesh, conforming to every copper
  layer's edges, shared by all layers.
* :mod:`heta.thermal.fem` - the layered P1 finite-element model, its
  assembly and the steady-state solve (with the convection / radiation
  iteration).
* :mod:`heta.thermal.build` - a :class:`~heta.thermal.fem.ThermalModel`
  from an imported board, its copper and the user's settings.
* :mod:`heta.thermal.closed_form` - closed-form solutions the model is
  validated against (docs/validation.md).
* :mod:`heta.thermal.fypa_grid` - FYPA's finite-difference board grid,
  copied as the cross-check.
"""
