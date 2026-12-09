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

## With `crossbridge.protocols`

The patterns above are also functions, for any model with the shared interface, including one
wrapped in `Myofilament` (calibration factors `ca_scale`, `force_scale`, `rate_scale`, and an
optional `buffer` model that reports the calcium binding rate instead). `Cells` drives one model
instance and records the lowest tension and any non-finite value (`health()`); a protocol that
needs fresh cells takes a factory, `make(n) -> model`.

| Function | What it runs |
|---|---|
| `force_calcium(make, calcium, sl, hold, dt)` | steady force-calcium curves, one cell per (length, calcium); `.tension`, `.summary` (Tmax, Ca50, n) |
| `length_tension(make, sl, calcium, hold, dt)` | steady tension against length |
| `drive(cells, dt, calcium, sl, dsl)` | prescribed calcium and length, one row per step: twitches |
| `length_segments(cells, ca, sl_start, segments, dt)` | linear length segments `(duration, end)` at fixed calcium: steps, ramps, release-restretch |
| `complex_modulus(cells, ca, sl0, freqs, amplitude)` | sinusoidal length changes: elastic and viscous moduli per unit strain |
| `isovelocity(make, ca, sl0, velocities)` | force at constant shortening velocity, read at `sl0` |

`force_calcium_summary`, `calcium_at_fraction`, `twitch_metrics`, `rise_times`, `recovery_rate`
(ktr) and `fit_force_velocity` (needs scipy) read the results.

```python
import numpy as np
from crossbridge import Land2017, Myofilament
from crossbridge.protocols import Cells, calcium_at_fraction, force_calcium, length_segments

calcium = np.logspace(-1, 1.5, 30)  # µM, increasing; the last level saturates
fca = force_calcium(lambda n: Land2017(n), calcium, sl=[1.9, 2.2], hold=2.0)
for sl, s in zip(fca.sl, fca.summary):
    print(f"SL {sl} µm: Tmax {s['Tmax']:.1f} kPa, Ca50 {s['Ca50']:.2f} µM, n {s['n']:.1f}")

ca = calcium_at_fraction(fca.tension[1], calcium, 0.5)  # half activation at 2.2 µm
cells = Cells(Land2017(1))
T0 = cells.hold(ca, 2.2, duration=2.0)[0]
trace = length_segments(cells, ca, 2.2, [(1e-3, 2.222), (0.2, 2.222)], dt=1e-4)  # 1 % in 1 ms, held
print(f"peak {trace.tension[:, 0].max() / T0:.2f}, end {trace.tension[-1, 0] / T0:.2f} of T0")

calibrated = force_calcium(lambda n: Myofilament(Land2017(n), ca_scale=2.0), calcium, sl=2.2, hold=2.0)
print(f"ca_scale 2: Ca50 {calibrated.summary[0]['Ca50']:.2f} µM")
```

This prints Tmax 41.5 / 53.7 kPa and Ca50 1.63 / 1.40 µM at 1.9 / 2.2 µm, a stretch response
peaking at 1.29 and ending at 0.92 of the tension before it, and Ca50 0.70 µM with `ca_scale` 2.
<!-- verified: the block above, run as written --> `demo/protocols.py` runs four protocols on four
models.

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
| `demo/protocols.py` | four models through `crossbridge.protocols` (about 150 s) |

Run them from a folder where the figures may land; the PNGs go into the current folder:

```bash
MPLBACKEND=Agg python demo/reproduce_figures_land2017.py
```

The scripts that are pages of the documentation save each figure as a PNG and then call
`plt.show()`, which without a display (or with `MPLBACKEND=Agg`) does nothing. The two that are
not, `reproduce_figures.py` and `reproduce_figures_rdq20mf.py`, write PNGs only with `--save`,
and otherwise only call `plt.show()` (crossbridge 0.6's `reproduce_figures_rdq20mf.py` saved
unless given `--show`, and `reproduce_figures.py` always saved). The zero-mech demos save and then
show. They need matplotlib (the `demos` extra). Times are for one Linux machine with numba.
