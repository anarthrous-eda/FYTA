"""Tune LVEL's cap on Meinders' cube: ``python -m studies.lvel_tuning.run
<name> ...`` runs the named variants (see VARIANTS; "all" for every one) and
adds them to ``studies/lvel_tuning/results.json`` (the figures quoted in
docs/meinders-cube-check.md, *Tuning LVEL*).

Each variant is LVEL with one set of :class:`fyta.cfd.turbulence.Lvel`
settings, run on two cases:

* Meinders' cube (studies/meinders_cube), as its own run script runs it
  (2,500 iterations, then 30 stretches of 50 averaged), at the Re_H given;
* a turbulent channel between two plates held hotter than the inflow, at
  Re_Dh 10,000, its developed Nusselt number and friction factor against
  Gnielinski's and Petukhov's (Incropera eq. 8.62, 8.21): the case the cap's
  0.01 was set on (FloTHERM: a channel's pressure drop).

The card runs it when there is one (single precision matrices, as FYTA's
default)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from fyta.cfd import fv2d, fv3d, gpu, turbulence as turb
from studies.meinders_cube import case as mc

OUT = Path(__file__).with_name("results.json")
SETTLE, STRETCH, STRETCHES = 2500, 50, 30
DEVICE = "gpu" if gpu.available() else "cpu"
PRECISION = "single"

#: name: (turbulence, Lvel settings, Meinders Re_H values)
VARIANTS: dict[str, tuple[str, turb.Lvel | None, tuple[int, ...]]] = {
    "laminar": ("laminar", None, (4440,)),
    "bare": ("lvel", turb.UNCAPPED, (4440,)),
    "autocap": ("lvel", turb.Lvel(), (4440,)),
}


def add_variant(name: str) -> None:
    """Variants named on the command line as ``cap<C>`` or ``cap<C>-prt<P>``
    or ``cap<C>-lp<L+>`` (e.g. ``cap0.005``) are made on the fly."""
    if name in VARIANTS:
        return
    kw: dict = {}
    for part in name.split("-"):
        for key, field in (("cap", "cap"), ("prt", "pr_t"), ("lp", "cap_l_plus"),
                           ("ls", "cap_length")):
            if part.startswith(key):
                kw[field] = float(part[len(key):])
    VARIANTS[name] = ("lvel", turb.Lvel(**kw), (4440,))


def meinders(re_h: int, turbulence: str, opts) -> dict:
    cc = mc.build(re_h, fine_mm=0.5)
    t0 = time.perf_counter()
    kw = {"tol": 1e-6, "turbulence": turbulence, "lvel": opts, "device": DEVICE,
          "precision": PRECISION}
    res = fv3d.solve(cc.case, max_iter=SETTLE, **kw)
    samples = []
    for _ in range(STRETCHES):
        res = fv3d.solve(cc.case, max_iter=STRETCH, init=res, **kw)
        samples.append(mc.face_coefficients(cc, res))
    keys = ("front", "back", "top", "side", "cube")
    mean = {k: float(np.mean([s[k] for s in samples])) for k in keys}
    spread = {k: float(np.std([s[k] for s in samples])) for k in keys}
    meas = mc.MEASURED[re_h]
    return {"re_h": re_h, "seconds": round(time.perf_counter() - t0, 1), "mean": mean,
            "spread": spread, "error": {k: mean[k] / meas[k] - 1.0 for k in keys}}


def channel(turbulence: str, opts, re_dh: float = 10000.0) -> dict:
    """Two plates 10 mm apart at 40 C, air in at 20 C and uniform speed;
    120 hydraulic diameters long. Nu and f at 100 diameters."""
    gap = 0.01
    dh = 2 * gap
    fl = fv3d.Fluid.air(20.0, g=(0.0, 0.0, 0.0))
    nu_k = fl.mu / fl.rho
    U = re_dh * nu_k / dh
    nx, nz = 240, 40
    xf = np.linspace(0, 120 * dh, nx + 1)
    zf = fv2d.stretched(0.0, gap, nz, 2.0)
    S = fv3d.Side3D
    sides = [S.uniform((1, nz), fv3d.INLET, vn=U, t=20.0), S.uniform((1, nz), fv3d.OPENING, t=20.0),
             S.uniform((nx, nz), fv3d.SYMMETRY), S.uniform((nx, nz), fv3d.SYMMETRY),
             S.uniform((nx, 1), fv3d.WALL, t=40.0, t_fixed=True),
             S.uniform((nx, 1), fv3d.WALL, t=40.0, t_fixed=True)]
    cs = fv3d.Case3D(xf, np.array([0.0, gap]), zf, fl, sides)
    t0 = time.perf_counter()
    res = fv3d.solve(cs, max_iter=6000, tol=1e-6, turbulence=turbulence, lvel=opts,
                     device=DEVICE, precision=PRECISION)
    i = int(100 / 120 * nx)
    dx, dz = np.diff(cs.xf), np.diff(cs.zf)
    q = res.boundary_heat()
    qw = -(q[4][i, 0] + q[5][i, 0]) / (2 * dx[i] * 1.0 * (cs.yf[1] - cs.yf[0]))
    uc = 0.5 * (res.u[i, 0, :] + res.u[i + 1, 0, :])
    tb = float((uc * res.T[i, 0, :] * dz).sum() / (uc * dz).sum())
    nu = qw / (40.0 - tb) * dh / fl.k
    # friction from the pressure gradient over 90 - 110 diameters
    i1, i2 = int(90 / 120 * nx), int(110 / 120 * nx)
    xc = 0.5 * (cs.xf[1:] + cs.xf[:-1])
    pm = res.p[:, 0, :].mean(axis=1)
    dpdx = (pm[i2] - pm[i1]) / (xc[i2] - xc[i1])
    f = -dpdx * dh / (0.5 * fl.rho * U * U)
    pr = fl.mu * fl.cp / fl.k
    f_p = (0.790 * math.log(re_dh) - 1.64) ** -2
    nu_g = (f_p / 8) * (re_dh - 1000) * pr / (1 + 12.7 * math.sqrt(f_p / 8) * (pr ** (2 / 3) - 1))
    return {"re_dh": re_dh, "iterations": res.iterations, "converged": res.converged,
            "seconds": round(time.perf_counter() - t0, 1), "nu": nu, "nu_gnielinski": nu_g,
            "nu_error": nu / nu_g - 1.0, "f": f, "f_petukhov": f_p, "f_error": f / f_p - 1.0}


def main(names: list[str]) -> None:
    out = json.loads(OUT.read_text()) if OUT.exists() else {"device": DEVICE,
                                                            "precision": PRECISION,
                                                            "variants": {}}
    if names == ["all"]:
        names = list(VARIANTS)
    for name in names:
        res_list = []
        if ":" in name:                      # name:re1,re2 adds Re values
            name, res_s = name.split(":")
            res_list = [int(r) for r in res_s.split(",")]
        add_variant(name)
        turbulence, opts, res_h = VARIANTS[name]
        row = out["variants"].setdefault(name, {"turbulence": turbulence,
                                                "settings": None if opts is None
                                                else opts.__dict__, "meinders": {}})
        if "channel" not in row:
            row["channel"] = channel(turbulence, opts)
            print(name, "channel", json.dumps({k: round(v, 3) for k, v in row["channel"].items()
                                               if isinstance(v, float)}), flush=True)
            OUT.write_text(json.dumps(out, indent=1))
        for re_h in res_list or res_h:
            if str(re_h) in row["meinders"]:
                continue
            m = meinders(re_h, turbulence, opts)
            row["meinders"][str(re_h)] = m
            print(name, re_h, m["seconds"], "s", json.dumps({k: round(v, 3)
                                                             for k, v in m["error"].items()}),
                  flush=True)
            OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
