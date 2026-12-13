"""Where LVEL's viscosity sits round Meinders' cube: ``python -m
studies.lvel_tuning.profiles <variant> ...`` (variants as run.py's). For
each, solves Re_H 4440 (2,500 iterations) and prints nu_t / nu along three
lines: up from the top face's middle, upstream from the front face's middle,
and out from a side face's middle; also the cap and where it applies."""
from __future__ import annotations

import sys

import numpy as np

from fyta.cfd import fv3d, turbulence as turb
from studies.lvel_tuning import run as lt
from studies.meinders_cube import case as mc


def main(names: list[str]) -> None:
    for name in names:
        lt.add_variant(name)
        turbulence, opts, _ = lt.VARIANTS[name]
        cc = mc.build(4440, fine_mm=0.5)
        cs = cc.case
        res = fv3d.solve(cs, max_iter=lt.SETTLE, tol=1e-6, turbulence=turbulence, lvel=opts,
                         device=lt.DEVICE, precision=lt.PRECISION)
        nu = cs.fluid.mu
        r = res.mu_t / nu
        xc, yc, zc = (0.5 * (f[1:] + f[:-1]) * 1e3 for f in (cs.xf, cs.yf, cs.zf))
        i_mid = int(np.argmin(abs(xc - 7.5)))
        j_mid = int(np.argmin(abs(yc - 7.5)))
        k_mid = int(np.argmin(abs(zc - 0.0)))
        L, D = turb.wall_scales(cs)
        vol = turb.cell_volumes(cs)
        sp = turb.cell_speed(res.u, res.v, res.w)
        cap = turb.cap_value(cs.fluid, L, cs.solid, vol, sp, opts or turb.Lvel())
        print(f"== {name}: cap = {cap / nu if cap else 0:.1f} nu; max L {L.max() * 1e3:.1f} mm")
        for label, line, coord in (
                ("above top (y mm)", r[i_mid, :, k_mid], yc),
                ("upstream of front (x mm)", r[:, j_mid, k_mid], xc),
                ("beside side (z mm)", r[i_mid, j_mid, :], zc)):
            if label.startswith("above"):
                sel = (coord > 15.0) & (coord < 30.0)
            elif label.startswith("upstream"):
                sel = (coord < 0.0) & (coord > -12.0)
            else:
                sel = (coord > 7.5) & (coord < 20.0)
            pts = "  ".join(f"{c:.1f}:{v:.1f}" for c, v in zip(coord[sel], line[sel], strict=True))
            print(f"  {label}: {pts}")
        far = (L > 0.125 * D) & ~cs.solid
        print(f"  share of air cells where the cap may apply: {far.sum() / (~cs.solid).sum():.2f}")
        f = mc.face_coefficients(cc, res)
        print("  faces:", {k: round(f[k] / mc.MEASURED[4440][k] - 1, 3)
                           for k in ("front", "back", "top", "side", "cube")}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
