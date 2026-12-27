"""VERA Core Physics Benchmark Problem 1 (PWR pin cell, hot zero power) set-up shared by every step.

Number densities are those of the benchmark specification (Godfrey, CASL-U-2012-0131-004 Rev. 4), copied from the
author's earlier benchmark script (Digital Twin project, 02_assembly/benchmark_vera_pincell.py).
Importing this module switches study 12's ray tracer to the VERA gap and cladding thickness. Studies 12 and 13
are imported, never modified."""
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY12 = HERE.parent / "12_Structured_Tracks"
STUDY13 = HERE.parent / "13_Table_Comparison"
sys.path.insert(0, str(STUDY12))
import pin  # noqa: E402

R_FUEL, R_CLAD_IN, R_CLAD_OUT, VERA_PITCH, VERA_ENRICHMENT = 0.4096, 0.418, 0.475, 1.26, 3.1
pin.GAP, pin.CLAD = R_CLAD_IN - R_FUEL, R_CLAD_OUT - R_CLAD_IN
DATA = HERE / "data"

MOD_565 = {"H1": 4.96224e-2, "O16": 2.48112e-2, "B10": 1.07070e-5, "B11": 4.30971e-5}
MOD_600 = {"H1": 4.41459e-2, "O16": 2.20729e-2, "B10": 9.52537e-6, "B11": 3.83408e-5}
STATES = {"1A": (565.0, 565.0, MOD_565), "1B": (600.0, 600.0, MOD_600),
          "1C": (600.0, 900.0, MOD_600), "1D": (600.0, 1200.0, MOD_600)}        # (T moderator, T fuel, moderator)
TRAIN_STATE = "1B"
FUEL = {"U234": 6.11864e-06, "U235": 7.18132e-04, "U236": 3.29861e-06, "U238": 2.21546e-02, "O16": 4.57642e-02}
GAP = {"He4": 2.68714e-05}
ZIRC4 = {"Cr50": 3.30121e-06, "Cr52": 6.36606e-05, "Cr53": 7.21860e-06, "Cr54": 1.79686e-06,
         "Fe54": 8.68307e-06, "Fe56": 1.36306e-04, "Fe57": 3.14789e-06, "Fe58": 4.18926e-07,
         "Zr90": 2.18865e-02, "Zr91": 4.77292e-03, "Zr92": 7.29551e-03, "Zr94": 7.39335e-03, "Zr96": 1.19110e-03,
         "Sn112": 4.68066e-06, "Sn114": 3.18478e-06, "Sn115": 1.64064e-06, "Sn116": 7.01616e-05,
         "Sn117": 3.70592e-05, "Sn118": 1.16872e-04, "Sn119": 4.14504e-05, "Sn120": 1.57212e-04,
         "Sn122": 2.23417e-05, "Sn124": 2.79392e-05, "Hf174": 3.54138e-09, "Hf176": 1.16423e-07,
         "Hf177": 4.11686e-07, "Hf178": 6.03806e-07, "Hf179": 3.01460e-07, "Hf180": 7.76449e-07}
NUCLIDES = sorted(set(FUEL) | set(GAP) | set(ZIRC4) | set(MOD_600))

GROUPS = np.array([1e-5, 0.625, 1e5, 2e7])
FINE = np.logspace(-5, np.log10(2e7), 201)
FISSILE = ("U234", "U235", "U238")
# (enrichment wt%, pitch cm, fuel radius cm); the VERA pin lies inside
BOX = np.array([[2.0, 5.0], [1.15, 1.40], [0.36, 0.44]])
SETS = {"train": (24, 1701, 17100000), "validation": (4, 1702, 17110000),       # cells, design seed, transport seed
        "develop": (6, 1703, 17120000), "test": (20, 1704, 17130000)}


def design(name, smoke=False):
    if name == "vera":
        cases = [{"case": f"vera_{s}", "enrichment": VERA_ENRICHMENT, "pitch": VERA_PITCH, "fuel_radius": R_FUEL,
                  "seed": 17140001 + i, "state": s} for i, s in enumerate(("1B", "1A", "1C", "1D"))]
        return cases[:1] if smoke else cases
    n, seed, base = SETS[name]
    rng = np.random.default_rng(seed)                  # Latin hypercube in numpy: same cells in every environment
    unit = np.stack([(rng.permutation(n) + rng.random(n)) / n for _ in BOX], 1)
    x = BOX[:, 0] + unit * (BOX[:, 1] - BOX[:, 0])
    cases = [{"case": f"{name}_{i:02}", "enrichment": round(float(a), 4), "pitch": round(float(b), 4),
              "fuel_radius": round(float(c), 4), "seed": base + i + 1, "state": TRAIN_STATE}
             for i, (a, b, c) in enumerate(x)]
    return cases[:8 if name == "train" else 2] if smoke else cases


def fuel_densities(enrichment):
    """Total uranium density of the benchmark; U-234/235/236 scale with enrichment. Exact at 3.1 wt%."""
    total = sum(v for k, v in FUEL.items() if k.startswith("U"))
    d = {k: FUEL[k] * enrichment / VERA_ENRICHMENT for k in ("U234", "U235", "U236")}
    return {**d, "U238": total - sum(d.values()), "O16": FUEL["O16"]}


def build(case, library):
    import openmc
    t_mod, t_fuel, water = STATES[case["state"]]

    def material(name, densities, temperature):
        m = openmc.Material(name=name)
        for nuclide, n in densities.items():
            m.add_nuclide(nuclide, n)
        m.set_density("sum")
        m.temperature = temperature
        return m

    fuel = material("fuel", fuel_densities(case["enrichment"]), t_fuel)
    gap = material("gap", GAP, t_fuel)
    clad = material("clad", ZIRC4, t_mod)
    mod = material("water", water, t_mod)
    mod.add_s_alpha_beta("c_H_in_H2O")
    materials = openmc.Materials([fuel, gap, clad, mod])
    materials.cross_sections = str(library)
    a, b, c = (openmc.ZCylinder(r=float(r)) for r in pin.radii(case["fuel_radius"]))
    box = openmc.model.RectangularPrism(case["pitch"], case["pitch"], boundary_type="reflective")
    cells = [openmc.Cell(name="fuel", fill=fuel, region=-a), openmc.Cell(name="gap", fill=gap, region=+a & -b),
             openmc.Cell(name="clad", fill=clad, region=+b & -c),
             openmc.Cell(name="water", fill=mod, region=+c & -box)]
    s = openmc.Settings()
    s.seed = case["seed"]
    s.output = {"tallies": False, "summary": False}
    s.temperature = {"method": "interpolation"}
    r = case["fuel_radius"]
    s.source = openmc.IndependentSource(space=openmc.stats.Box((-r, -r, -.5), (r, r, .5)),
                                        constraints={"fissionable": True})
    return openmc.Model(openmc.Geometry(cells), materials, s), cells
