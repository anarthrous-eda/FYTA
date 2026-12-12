"""Run the phase-0 cases in OpenFOAM v2606 (the native Windows build), for a
cross-check of FYTA's prototype against an established code.

OpenFOAM is not part of FYTA: it is installed outside the repository (by
default in ``C:\\CTD\\Anarthrous\\FYTA-CFD-engines\\openfoam-v2606``, or
``FYTA_OPENFOAM_DIR``), used here only as a reference.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OF_ROOT = Path(os.environ.get("FYTA_OPENFOAM_DIR",
                              r"C:\CTD\Anarthrous\FYTA-CFD-engines\openfoam-v2606"))
OF_HOME = OF_ROOT / "msys64" / "home" / "ofuser" / "OpenFOAM"
OF_DIR = OF_HOME / "OpenFOAM-v2606"
OF_BIN = OF_DIR / "platforms" / "win64MingwDPInt32Opt" / "bin"
#: The MS-MPI runtime (msmpi.dll), which OpenFOAM's libraries link to even
#: in a serial run. Its installer needs administrator rights; the DLL from
#: conda-forge's ``msmpi`` package (10.1.2, unpacked) serves as well.
MSMPI_BIN = Path(os.environ.get("FYTA_MSMPI_BIN",
                                str(OF_ROOT.parent / "msmpi-extract" / "Library" / "bin")))

HEADER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
"""


def available() -> bool:
    return (OF_BIN / "blockMesh.exe").is_file()


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(HOME=str(OF_HOME), WM_PROJECT="OpenFOAM", WM_PROJECT_VERSION="v2606",
               WM_PROJECT_DIR=str(OF_DIR), FOAM_ETC=str(OF_DIR / "etc"))
    env["PATH"] = os.pathsep.join([str(OF_BIN), str(MSMPI_BIN), env.get("PATH", "")])
    return env


def write(path: Path, cls: str, obj: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER.format(cls=cls, obj=obj) + body, newline="\n")


def run(case: Path, app: str, *args: str, log: str | None = None) -> tuple[str, float]:
    """Run *app* in *case*; returns (log text, wall seconds). Raises on failure."""
    t0 = time.perf_counter()
    exe = OF_BIN / f"{app}.exe"
    p = subprocess.run([str(exe), "-case", str(case), *args], env=_env(),
                       capture_output=True, text=True)
    dt = time.perf_counter() - t0
    out = p.stdout + p.stderr
    (case / f"log.{log or app}").write_text(out, newline="\n")
    if p.returncode != 0:
        raise RuntimeError(f"{app} failed ({p.returncode}) in {case}:\n{out[-3000:]}")
    return out, dt


def graded_faces(n: int, ratio: float) -> np.ndarray:
    """Faces of a blockMesh edge 0..1 graded ``((0.5 0.5 R) (0.5 0.5 1/R))``:
    each half of *n* / 2 cells, the last cell of the first half *ratio* times
    its first."""
    h = n // 2
    r = ratio ** (1.0 / (h - 1))
    s = r ** np.arange(h)
    s = 0.5 * s / s.sum()
    half = np.concatenate([[0.0], np.cumsum(s)])
    return np.concatenate([half, 1.0 - half[-2::-1]])


def read_field(path: Path) -> np.ndarray:
    """An ascii ``internalField nonuniform List<...>`` (scalars or vectors)."""
    text = path.read_text()
    m = re.search(r"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", text)
    if m is None:
        m2 = re.search(r"internalField\s+uniform\s+([^;]+);", text)
        raise ValueError(f"{path}: uniform field {m2.group(1) if m2 else '?'}")
    kind, n = m.group(1), int(m.group(2))
    body = text[m.end():]
    if kind == "scalar":
        return np.array(body.split(None, n)[:n], float)
    nums = re.findall(r"\(([^()]*)\)", body)[:n]
    return np.array([s.split() for s in nums], float)


def latest_time(case: Path) -> Path:
    times = [d for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[\d.e+-]+", d.name)
             and d.name != "0"]
    if not times:
        raise RuntimeError(f"{case}: no results written")
    return max(times, key=lambda d: float(d.name))


# --- the de Vahl Davis cavity --------------------------------------------------------------


@dataclass
class OfCavity:
    case: Path
    xf: np.ndarray
    T: np.ndarray        # (n, n) [i, j]
    U: np.ndarray        # (n, n, 3)
    iterations: int
    seconds: float
    converged: bool


def cavity(case: Path, ra: float, n: int = 128, ratio: float = 14.0,
           pr: float = 0.71, max_iter: int = 30000) -> OfCavity:
    """The cavity of :func:`studies.cfd_engine.cases.cavity` in
    buoyantBoussinesqSimpleFoam: the same dimensionless set-up (L = 1,
    alpha = 1, T 1 and 0 on the side walls), second-order upwind convection,
    laminar."""
    if case.exists():
        import shutil
        shutil.rmtree(case)
    g = f"(({0.5} {0.5} {ratio}) ({0.5} {0.5} {1.0 / ratio}))"
    write(case / "system" / "blockMeshDict", "dictionary", "blockMeshDict", f"""
convertToMeters 1;
vertices ((0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 0.01) (1 0 0.01) (1 1 0.01) (0 1 0.01));
blocks ( hex (0 1 2 3 4 5 6 7) ({n} {n} 1) simpleGrading ({g} {g} 1) );
boundary
(
    hot       {{ type wall; faces ((0 4 7 3)); }}
    cold      {{ type wall; faces ((1 2 6 5)); }}
    adiabatic {{ type wall; faces ((0 1 5 4) (3 7 6 2)); }}
    frontAndBack {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }}
);
""")
    write(case / "system" / "controlDict", "dictionary", "controlDict", f"""
application     buoyantBoussinesqSimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {max_iter};
deltaT          1;
writeControl    timeStep;
writeInterval   {max_iter};
purgeWrite      0;
writeFormat     ascii;
writePrecision  12;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable false;
""")
    write(case / "system" / "fvSchemes", "dictionary", "fvSchemes", """
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,T)      bounded Gauss linearUpwind grad(T);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
""")
    write(case / "system" / "fvSolution", "dictionary", "fvSolution", """
solvers
{
    p_rgh { solver GAMG; smoother GaussSeidel; tolerance 1e-10; relTol 0.01; }
    "(U|T)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0.1; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    pRefCell        0;
    pRefValue       0;
    residualControl { p_rgh 1e-7; U 1e-7; T 1e-7; }
}
relaxationFactors
{
    fields { p_rgh 0.3; }
    equations { U 0.7; T 0.8; }
}
""")
    write(case / "constant" / "transportProperties", "dictionary", "transportProperties", f"""
transportModel  Newtonian;
nu              {pr};
beta            1;
TRef            0.5;
Pr              {pr};
Prt             0.85;
""")
    write(case / "constant" / "g", "uniformDimensionedVectorField", "g", f"""
dimensions      [0 1 -2 0 0 0 0];
value           (0 {-ra * pr} 0);
""")
    write(case / "constant" / "turbulenceProperties", "dictionary", "turbulenceProperties",
          "\nsimulationType laminar;\n")
    walls = "hot|cold|adiabatic"
    write(case / "0" / "T", "volScalarField", "T", """
dimensions      [0 0 0 1 0 0 0];
internalField   uniform 0.5;
boundaryField
{
    hot          { type fixedValue; value uniform 1; }
    cold         { type fixedValue; value uniform 0; }
    adiabatic    { type zeroGradient; }
    frontAndBack { type empty; }
}
""")
    write(case / "0" / "U", "volVectorField", "U", f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{{
    "({walls})"  {{ type noSlip; }}
    frontAndBack {{ type empty; }}
}}
""")
    for name, wall in (("p_rgh", "fixedFluxPressure"), ("p", "calculated")):
        write(case / "0" / name, "volScalarField", name, f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{{
    "({walls})"  {{ type {wall}; value uniform 0; }}
    frontAndBack {{ type empty; }}
}}
""")
    write(case / "0" / "alphat", "volScalarField", "alphat", f"""
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;
boundaryField
{{
    "({walls})"  {{ type calculated; value uniform 0; }}
    frontAndBack {{ type empty; }}
}}
""")
    run(case, "blockMesh")
    log, secs = run(case, "buoyantBoussinesqSimpleFoam")
    m = re.search(r"converged in (\d+) iterations", log)
    its = int(m.group(1)) if m else max_iter
    t = latest_time(case)
    T = read_field(t / "T").reshape(n, n).T
    U = read_field(t / "U").reshape(n, n, 3).transpose(1, 0, 2)
    return OfCavity(case, graded_faces(n, ratio), T, U, its, secs, m is not None)


def board_in_box(case: Path, cell: float = 0.0004, iterations: int = 6000,
                 depth: float = 0.01) -> dict[str, dict[str, np.ndarray]]:
    """:func:`studies.cfd_engine.cases.board_in_box` in chtMultiRegionSimpleFoam:
    regions ``air`` (laminar, Boussinesq at the walls' temperature), ``board``
    and ``part``; the part's power as an absolute source over a mesh *depth*
    deep. Returns, per region, the cell centres ``C`` (m) and ``T`` (C) of
    the last iteration, plus ``T_prev`` from 1000 iterations before it."""
    from fyta.thermal.convection import KELVIN
    from studies.cfd_engine.cases import BOX
    from fyta.cfd.fv2d import Fluid
    done = case / str(iterations)
    if (done / "part" / "T").is_file() and (case / "log.chtMultiRegionSimpleFoam").is_file():
        return _read_board_box(case, KELVIN)       # already run: read it
    if case.exists():
        import shutil
        shutil.rmtree(case)
    b = BOX
    fl = Fluid.air(b["t_wall"])
    tw = b["t_wall"] + KELVIN
    nx, ny = round(b["w"] / cell), round(b["h"] / cell)
    write(case / "system" / "blockMeshDict", "dictionary", "blockMeshDict", f"""
convertToMeters 1;
vertices ((0 0 0) ({b['w']} 0 0) ({b['w']} {b['h']} 0) (0 {b['h']} 0)
          (0 0 {depth}) ({b['w']} 0 {depth}) ({b['w']} {b['h']} {depth}) (0 {b['h']} {depth}));
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading (1 1 1) );
boundary
(
    walls        {{ type wall; faces ((0 4 7 3) (1 2 6 5) (0 1 5 4) (3 7 6 2)); }}
    frontAndBack {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }}
);
""")

    def box(name: str, r: tuple[float, float, float, float]) -> str:
        return (f"{{ name {name}Set; type cellSet; action new; source boxToCell; "
                f"box ({r[0]} {r[2]} -1) ({r[1]} {r[3]} 1); }}\n"
                f"    {{ name {name}; type cellZoneSet; action new; source setToCellZone; "
                f"set {name}Set; }}\n")
    write(case / "system" / "topoSetDict", "dictionary", "topoSetDict", f"""
actions
(
    {box('board', b['board'])}    {box('part', b['part'])}
    {{ name airSet; type cellSet; action new; source boxToCell; box (-1 -1 -1) (1 1 1); }}
    {{ name airSet; type cellSet; action subtract; source cellToCell; set boardSet; }}
    {{ name airSet; type cellSet; action subtract; source cellToCell; set partSet; }}
    {{ name air; type cellZoneSet; action new; source setToCellZone; set airSet; }}
);
""")
    write(case / "system" / "controlDict", "dictionary", "controlDict", f"""
application     chtMultiRegionSimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {iterations};
deltaT          1;
writeControl    timeStep;
writeInterval   1000;
purgeWrite      2;
writeFormat     ascii;
writePrecision  12;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable false;
""")
    write(case / "system" / "fvSchemes", "dictionary", "fvSchemes", """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
    write(case / "system" / "fvSolution", "dictionary", "fvSolution", "\n")
    write(case / "constant" / "regionProperties", "dictionary", "regionProperties",
          "\nregions ( fluid (air) solid (board part) );\n")
    write(case / "constant" / "g", "uniformDimensionedVectorField", "g", """
dimensions      [0 1 -2 0 0 0 0];
value           (0 -9.80665 0);
""")
    write(case / "constant" / "air" / "g", "uniformDimensionedVectorField", "g", """
dimensions      [0 1 -2 0 0 0 0];
value           (0 -9.80665 0);
""")
    pr = fl.mu * fl.cp / fl.k
    write(case / "constant" / "air" / "thermophysicalProperties", "dictionary",
          "thermophysicalProperties", f"""
thermoType
{{
    type heRhoThermo; mixture pureMixture; transport const; thermo hConst;
    equationOfState Boussinesq; specie specie; energy sensibleEnthalpy;
}}
mixture
{{
    specie {{ molWeight 28.9; }}
    equationOfState {{ rho0 {fl.rho}; T0 {tw}; beta {fl.beta}; }}
    thermodynamics {{ Cp {fl.cp}; Hf 0; }}
    transport {{ mu {fl.mu}; Pr {pr}; }}
}}
""")
    write(case / "constant" / "air" / "turbulenceProperties", "dictionary",
          "turbulenceProperties", "\nsimulationType laminar;\n")
    write(case / "constant" / "air" / "radiationProperties", "dictionary",
          "radiationProperties", "\nradiation off;\nradiationModel none;\n")
    for region, k, rho, cp in (("board", b["k_board"], 1850, 1100),
                               ("part", b["k_part"], 3000, 800)):
        write(case / "constant" / region / "thermophysicalProperties", "dictionary",
              "thermophysicalProperties", f"""
thermoType
{{
    type heSolidThermo; mixture pureMixture; transport constIso; thermo hConst;
    equationOfState rhoConst; specie specie; energy sensibleEnthalpy;
}}
mixture
{{
    specie {{ molWeight 50; }}
    transport {{ kappa {k}; }}
    thermodynamics {{ Hf 0; Cp {cp}; }}
    equationOfState {{ rho {rho}; }}
}}
""")
        write(case / "constant" / region / "radiationProperties", "dictionary",
              "radiationProperties", "\nradiation off;\nradiationModel none;\n")
        write(case / "system" / region / "fvSchemes", "dictionary", "fvSchemes", """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default none; laplacian(alpha,h) Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
        write(case / "system" / region / "fvSolution", "dictionary", "fvSolution", """
solvers { h { solver PCG; preconditioner DIC; tolerance 1e-9; relTol 0.01; maxIter 200; } }
SIMPLE { nNonOrthogonalCorrectors 0; }
relaxationFactors { equations { h 1; } }
""")
    write(case / "system" / "part" / "fvOptions", "dictionary", "fvOptions", f"""
partPower
{{
    type            scalarSemiImplicitSource;
    selectionMode   all;
    volumeMode      absolute;
    sources {{ h ({b['power'] * depth} 0); }}
}}
""")
    write(case / "system" / "air" / "fvSchemes", "dictionary", "fvSchemes", """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,K)      bounded Gauss linear;
    div(phi,h)      bounded Gauss linearUpwind grad(h);
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
    write(case / "system" / "air" / "fvSolution", "dictionary", "fvSolution", """
solvers
{
    rho   { solver PCG; preconditioner DIC; tolerance 1e-9; relTol 0; maxIter 200; }
    p_rgh { solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.01; maxIter 200; }
    "(U|h)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.1; maxIter 200; }
}
SIMPLE
{
    momentumPredictor yes;
    nNonOrthogonalCorrectors 0;
    pRefCell        0;
    pRefValue       1e5;
    rhoMin          0.5;
    rhoMax          2;
}
relaxationFactors
{
    fields { rho 1; p_rgh 0.3; }
    equations { U 0.7; h 0.8; }
}
""")
    run(case, "blockMesh")
    run(case, "topoSet")
    run(case, "splitMeshRegions", "-cellZones", "-overwrite")

    def tfield(region: str, kappa: str) -> str:
        return f"""
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {tw};
boundaryField
{{
    ".*"         {{ type zeroGradient; }}
    walls        {{ type fixedValue; value uniform {tw}; }}
    "{region}_to_.*"
    {{
        type compressible::turbulentTemperatureCoupledBaffleMixed;
        Tnbr T; kappaMethod {kappa}; value uniform {tw};
    }}
    frontAndBack {{ type empty; }}
}}
"""
    p_body = """
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 1e5;
boundaryField
{{
    ".*"         {{ type {t}; value uniform 1e5; }}
    frontAndBack {{ type empty; }}
}}
"""
    write(case / "0" / "air" / "T", "volScalarField", "T", tfield("air", "fluidThermo"))
    write(case / "0" / "air" / "U", "volVectorField", "U", """
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    ".*"         { type noSlip; }
    frontAndBack { type empty; }
}
""")
    write(case / "0" / "air" / "p_rgh", "volScalarField", "p_rgh",
          p_body.format(t="fixedFluxPressure"))
    write(case / "0" / "air" / "p", "volScalarField", "p", p_body.format(t="calculated"))
    for region in ("board", "part"):
        write(case / "0" / region / "T", "volScalarField", "T", tfield(region, "solidThermo"))
        write(case / "0" / region / "p", "volScalarField", "p", p_body.format(t="calculated"))
    run(case, "chtMultiRegionSimpleFoam")
    return _read_board_box(case, KELVIN)


def _read_board_box(case: Path, kelvin: float) -> dict[str, dict[str, np.ndarray]]:
    times = sorted((d for d in case.iterdir() if d.is_dir()
                    and re.fullmatch(r"\d+", d.name) and d.name != "0"),
                   key=lambda d: int(d.name))
    out: dict[str, dict[str, np.ndarray]] = {}
    for region in ("air", "board", "part"):
        if not (times[-1] / region / "C").is_file():
            run(case, "postProcess", "-func", "writeCellCentres", "-region", region,
                "-time", times[-1].name, log=f"C.{region}")
        out[region] = {"C": read_field(times[-1] / region / "C")[:, :2],
                       "T": read_field(times[-1] / region / "T") - kelvin,
                       "T_prev": read_field(times[-2] / region / "T") - kelvin}
    log = (case / "log.chtMultiRegionSimpleFoam").read_text()
    m = re.findall(r"ExecutionTime = ([\d.e+-]+) s", log)
    out["run"] = {"seconds": np.array(float(m[-1]) if m else float("nan")),
                  "iterations": np.array(int(times[-1].name))}
    return out


def cavity_metrics(r: OfCavity, ra: float):
    """As :func:`studies.cfd_engine.cases.cavity_metrics`, from cell values."""
    from studies.cfd_engine.cases import CavityResult, _peak, wall_gradient
    xf = r.xf
    xc = 0.5 * (xf[1:] + xf[:-1])
    dx = np.diff(xf)
    n = len(xc)
    h = np.array([xc[0], xc[1]])
    grad = np.array([wall_gradient(1.0, r.T[:2, j], h) for j in range(n)])
    nu_grad = float(-(grad * dx).sum())
    nu_flux = float(((1.0 - r.T[0, :]) / xc[0] * dx).sum())
    m = n // 2
    u_mid = 0.5 * (r.U[m - 1, :, 0] + r.U[m, :, 0])
    v_mid = 0.5 * (r.U[:, m - 1, 1] + r.U[:, m, 1])
    u_max, y_u = _peak(xc, u_mid)
    v_max, x_v = _peak(xc, v_mid)
    return CavityResult(ra, n, nu_flux, nu_grad, u_max, y_u, v_max, x_v, float("nan"),
                        r.iterations, r.seconds, r.converged)
