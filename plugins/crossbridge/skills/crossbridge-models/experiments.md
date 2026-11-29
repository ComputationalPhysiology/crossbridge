# Standalone experiments

The model alone, with calcium and sarcomere length prescribed. Times in s, calcium in µM, lengths
in µm.

## Prescribed calcium transients

| Function | What it is | Use with |
|---|---|---|
| `calcium_trace(t, t_start=0.0, c0=0.1, cmax=1.1, tau1=0.02, tau2=0.11, t0=0.1)` | a synthetic difference-of-exponentials twitch, rising at `t0` | quick tests; not physiological data |
| `utils.rice_calcium(t, amplitude=1.45, diastolic=0.09, ...)` | Rice et al.'s Eqs. 54–55 transient | Rice2008, Tran2010 |
| `utils.janssen_calcium(t, frequency)` | fits to measured rat transients at 2–10 Hz | Tewari2016, Marzban2020 |
| `utils.musgrave_calcium(t, diabetic=False)` | a fit to 1 Hz human atrial transients | Musgrave2025 |
| `utils.sl_trace(t, SL0=2.2, SL1=2.046, ...)` | a synthetic shortening and relengthening | a length protocol to test with |

All take an array of times and return an array; drive a model with the transient it was fitted
with when reproducing its paper. Each model's calcium sensitivity differs: a transient that
activates one model fully can leave another at rest ([models.md](models.md)).

## A twitch

The pattern in SKILL.md Step 4: step at a fixed `dt`, read `get_active_tension()` after each
step. To compare lengths, give each cell its own length in one instance:

```python
import numpy as np
from crossbridge import Land2017, calcium_trace

dt = 1e-3
t = np.arange(0.0, 1.0, dt)
SL = np.array([1.9, 2.0, 2.2])
model = Land2017(num_cells=SL.size)
Ta = np.zeros((t.size, SL.size))
for i, ca in enumerate(calcium_trace(t)):
    model.advance_step(dt, ca, SL)
    Ta[i] = model.get_active_tension()
```

A model starts from `reset()`'s state, which is not always rest: most compute troponin's for a
diastolic calcium `Ca0` in `default_parameters()`, but leave the crossbridges unattached, and
Land2017 with `torord_land_parameters()` takes ~300 ms to settle. Before a twitch, run 1 s at the
diastolic calcium; for a periodic transient, run a few beats and report the last.

## Force–calcium (force–pCa) curves

One cell per (length, calcium) pair, held until steady:

```python
import numpy as np
from crossbridge import Land2017

pCa = np.linspace(7.0, 4.5, 26)
SL = np.array([1.9, 2.0, 2.2])
SL_grid, pCa_grid = np.meshgrid(SL, pCa, indexing="ij")  # one cell per (SL, pCa)
calcium = 10.0 ** (-pCa_grid.ravel()) * 1e6  # M -> µM
model = Land2017(num_cells=calcium.size)
for _ in range(2000):  # 2 s at 1 ms: long enough to settle
    model.advance_step(1e-3, calcium, SL_grid.ravel())
Ta = model.get_active_tension().reshape(SL_grid.shape)
for sl, row in zip(SL, Ta):
    half = np.interp(row.max() / 2, row, pCa)  # tension rises as pCa falls
    print(f"SL {sl} µm: max {row.max():.1f} kPa, pCa50 {half:.2f}")
```

Land2017 with its defaults: maximum 41.5 / 46.2 / 53.7 kPa and pCa50 5.79 / 5.81 / 5.86 at SL
1.9 / 2.0 / 2.2 µm (length-dependent activation).
<!-- verified: the block above, run as written --> Check that the tension has settled: double
the time and compare (Land2017: equal to 6 digits at 2 and 4 s). The slow models (Tewari2016,
Marzban2020, RDQ18) cost more per cell, so keep the grid small or numba installed.

## Length changes

Pass the new length and the velocity `dSL` (µm/s) that brought it there. If `dSL` is omitted the
models estimate it from the previous call's length; give it explicitly when the length jumps, so
the velocity is the one you mean.

```python
from crossbridge import Land2017

dt, SL0, step = 1e-4, 2.2, -0.01 * 2.2  # 1 % release, applied over one 0.1 ms step
model = Land2017(num_cells=1)
for _ in range(20000):  # settle at 2 µM, 2 s
    model.advance_step(dt, 2.0, SL0)
before = model.get_active_tension()[0]
model.advance_step(dt, 2.0, SL0 + step, step / dt)  # dSL in µm/s
after = model.get_active_tension()[0]
trace = []
for _ in range(2000):  # 200 ms of recovery at the new length
    model.advance_step(dt, 2.0, SL0 + step, 0.0)
    trace.append(model.get_active_tension()[0])
print(f"before {before:.1f} kPa, right after {after:.1f} kPa, 200 ms later {trace[-1]:.1f} kPa")
```

This prints 40.3, 28.1 and 38.0 kPa: the drop is the crossbridges' strain, the recovery their
redistribution. RDQ18 has no such response (`Ka` = 0).
<!-- verified: the block above, run as written; RDQ18 get_active_stiffness() is 0 throughout a twitch --> For protocols that detach crossbridges
(tension redevelopment, `ktr`), or very large or fast steps in the strain-moment models
(Tewari2016, Marzban2020, whose moment closure grows without bound past about 440 µm/s), set the
state directly with `get_state()`/`set_state(state)` instead of a length step; the papers' demo
scripts show how.

## Isometric and isotonic muscle with zero-mech

`demo/holzapfel_torord_isometric.py` and `demo/holzapfel_torord_isotonic.py` drive RDQ18 with a
cell model's calcium and a Holzapfel–Ogden material from zero-mech: a muscle held at its length,
and one shortening freely. They need the `demos` extra (zero-mech, gotranx) and download the cell
model (ToR-ORd's CellML) when run. Swap RDQ18 for a faster model through `get_model` if the run
is slow.

## The papers' figures

One script per model reproduces its paper's results; each script's docstring says what does and
does not reproduce.

| Script | Model |
|---|---|
| `demo/reproduce_figures.py` | RDQ18 |
| `demo/reproduce_figures_rdq20mf.py` | RDQ20MF |
| `demo/reproduce_figures_land2017.py` | Land2017 (4 s) |
| `demo/reproduce_figures_lewalle2024.py` | Lewalle2024 |
| `demo/reproduce_figures_tewari2016.py` | Tewari2016 |
| `demo/reproduce_figures_marzban2020.py` | Marzban2020 |
| `demo/reproduce_figures_musgrave2025.py` | Musgrave2025 |
| `demo/reproduce_figures_rice2008.py` | Rice2008 |
| `demo/reproduce_figures_tran2010.py` | Tran2010 |
| `demo/compare_models.py` | every registered model through one protocol (about 100 s) |

Run them from a folder where the figures may land; the PNGs go into the current folder:

```bash
python demo/reproduce_figures_land2017.py --save
```

Every figure script writes PNGs only with `--save`, and otherwise calls `plt.show()`, which shows
nothing on a machine without a display (crossbridge 0.6's `reproduce_figures_rdq20mf.py` saved
unless given `--show`, and `reproduce_figures.py` always saved). The zero-mech demos save and then
show. They need matplotlib (the `demos` extra). Times are for one Linux machine with numba.
