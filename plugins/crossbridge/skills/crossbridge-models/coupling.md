# Coupling to a cell model and to mechanics

A contraction model sits between electrophysiology (which gives calcium) and mechanics (which gives
the sarcomere length and takes the tension). The three sides rarely agree on units:

| Quantity | Cell model (most, e.g. gotranx-generated) | crossbridge | Mechanics (zero-mech, fenicsx-pulse) |
|---|---|---|---|
| time | ms | s | s (fenicsx-pulse), any (zero-mech) |
| calcium | mM | µM | — |
| length | — | sarcomere length, µm | stretch λ, dimensionless |
| tension | — | kPa | kPa |

None of these mismatches raises. Convert once, at the boundary, in named lines.

## Calcium from a cell model

crossbridge contains no cell (electrophysiology) model, but any model that gives the cytosolic
calcium concentration can drive it: the user's own code, or a published model, for instance one
from odezoo turned into Python (or C) with gotranx (see the odezoo-models and gotranx-odes
skills). Ask the user which model, its time and calcium units, its cell type or variant, and how
many beats it needs to reach a periodic state.

**One way** (the tension does not change the calcium) is the simple and common case: run the cell
model unchanged and drive the contraction model with its calcium. The cell model keeps its own
troponin buffer, so calcium is buffered once. The pattern, with the cell model's step written as
`cell_step` and its calcium as `cell_calcium` (placeholders for the user's model, here in ms and
mM):

```python
import numpy as np
from crossbridge import Land2017

dt_cell = 0.05  # ms, the cell model's own step
dt = 1.0  # ms, the contraction model's step (it sub-steps internally)
n_beats, beat = 5, 1000.0  # ms, 1 Hz
# the set calibrated for ToR-ORd / ORd calcium; with another cell model, check it (below)
model = Land2017(num_cells=1, params=Land2017.torord_land_parameters())

t = 0.0
Ta = []
for _ in range(int(n_beats * beat / dt)):
    calcium = []
    for _ in range(int(dt / dt_cell)):  # advance the cell model over one contraction step
        state = cell_step(state, t, dt_cell)
        calcium.append(cell_calcium(state))
        t += dt_cell
    ca_uM = 1000.0 * np.mean(calcium)  # mM -> µM, held over the step
    model.advance_step(dt / 1000.0, ca_uM, 1.8)  # ms -> s; SL in µm
    Ta.append(model.get_active_tension()[0])  # kPa, at the end of the step
Ta_last_beat = np.array(Ta[-int(beat / dt) :])
```

- **Run the contraction model through every beat**, not only the one you report: a model started
  from `reset()` needs time to settle (Land2017 with `torord_land_parameters()` ~300 ms), and a
  cell model takes several beats to settle too. Report the last beat once it changes no more.
- **The steps need not match.** Hold the calcium over each contraction step (its mean or its value
  at the start); 1 ms is a good contraction step, with the cell model at its own.
- **The parameter set belongs to the cell model.** A contraction model calibrated to one cell
  model's transient can be far off with another's: Land2017's defaults are for skinned cells;
  `torord_land_parameters()` was calibrated for ToR-ORd and ORd; with another cell model check the
  twitch and say so ([models.md](models.md)).
- With calcium left in mM a transient gives almost no tension (Land2017: 0.002 kPa where 4.8 kPa
  was expected), and with Land2017's skinned defaults an intact transient gives a few tenths of a
  kPa ([gotchas.md](gotchas.md)).
<!-- verified: the block above run as written with cell_step / cell_calcium wrapping a generated ToR-ORd-dynCl endo (odezoo torord_dyn_cl, gotranx generalized_rush_larsen, state = its init_state_values()): peaks 13.06 kPa at 148 ms on beat 1, then 12.17 / 12.19 / 12.21 / 12.22 kPa at 152 ms; driving a fresh model with beat 5's calcium alone gave 12.66 kPa at 149 ms (the start-up transient). Calcium in mM: 0.002 kPa (defaults, SL 2.2). The placeholders are not runnable on their own -->

**Two way** (tension and calcium interact; needed when troponin buffering should follow the
contraction model's state, or for length-dependent calcium) moves troponin to the contraction
model:

1. Remove troponin from the cell model's calcium buffering (for a rapid-buffering model such as
   ORd or ToR-ORd, the troponin term of the buffering factor; for a model with a troponin state,
   that state and its flux).
2. Add the troponin flux back to its calcium equation, computed from crossbridge:
   `J_TRPN = model.get_calcium_binding_rate() * trpnmax / 1000` in mM/ms, with `trpnmax` the cell
   model's total troponin in mM (0.07 mM in ORd and ToR-ORd) and the rate a fraction per second,
   hence the 1000. In ToR-ORd-Land it enters inside the remaining (calmodulin) buffering factor,
   `dcai/dt = Bcai * (... - J_TRPN)`.

Without step 1 calcium is buffered twice; without step 2 it is not buffered at all; neither
raises. `get_calcium_binding_rate()` is the mean over the last step, so the calcium handed back is
exactly what the model bound. simcardemsx's Ca_i-split backend does both steps.

## Length from mechanics

The mechanics' fibre stretch λ is 1 in its reference configuration. Map it to a sarcomere length
with a reference length you choose and state:

- `SL = λ × SL_ref`, `dSL = (λ_new - λ_old) × SL_ref / dt` (µm, µm/s, `dt` in s).
- `SL_ref` is a modelling choice, not a property of either library: the sarcomere length of the
  unloaded or end-diastolic geometry, often 1.8–2.2 µm. simcardemsx defaults it to the model's
  `SL0` (1.8 µm for Land2017). Tension depends strongly on it ([models.md](models.md)).

## Stable segregated coupling: use `Ka`

A segregated (staggered) scheme advances the contraction model, then solves the mechanics with
the tension held fixed. With the tension as a dead load the scheme oscillates whenever the active
stiffness exceeds the tissue's passive stiffness, and a smaller `dt` makes it worse (Regazzoni
& Quarteroni 2020). The fix is to add the active stiffness `Ka` to the mechanics solve:

`T = Ta + Ka × (SL_ref / SL0) × (λ_new - λ_old)`

where `Ka = model.get_active_stiffness()` is per unit `Lambda = SL / SL0` and the factor
`SL_ref / SL0` converts it to the solver's stretch (it is 1 when `SL_ref == SL0`). In this
segregated scheme the term only has to be about the right size: with the factor left out, the
fibre below stayed stable, with a similar error. It matters where `Ka` is used as the derivative of the
tension, such as a Newton tangent in a monolithic scheme. A 0D check, an unloaded fibre with
passive stiffness `E`:

```python
import numpy as np
from crossbridge import Land2017, calcium_trace

E, SL_ref, dt = 20.0, 2.0, 1e-3  # kPa, µm, s
t = np.arange(0.0, 0.5, dt)
calcium_uM = calcium_trace(t, c0=0.08, cmax=0.5)  # a sub-micromolar, intact-like transient
model = Land2017(num_cells=1, params=Land2017.torord_land_parameters())
SL0 = Land2017.default_parameters()["SL0"]
lam, lam_old = 1.0, 1.0
for ca in calcium_uM:
    model.advance_step(dt, ca, lam * SL_ref, (lam - lam_old) * SL_ref / dt)
    Ta = model.get_active_tension()[0]
    Ka = model.get_active_stiffness()[0] * SL_ref / SL0
    lam_old = lam
    lam = (E - Ta + Ka * lam) / (E + Ka)  # solves E (lam - 1) + Ta + Ka (lam - lam_old) = 0
```

Measured on this fibre over 500 ms: without the `Ka` term the stretch flips direction hundreds to
thousands of times and goes negative at `dt` = 1, 0.25 and 0.1 ms alike (worst at 0.1 ms); with
it, it shortens smoothly to λ = 0.747, relengthens, and converges at first order (error 1.3e-2,
2.9e-3, 7.4e-4 against a 0.05 ms reference). RDQ18 has `Ka` = 0 and needs no stabilization, but
it also has no force–velocity behaviour.
<!-- verified: the block above, min λ 0.7471 (0.746 at 0.25 and 0.1 ms); the sweep over dt (346 / 1332 / 3458 flips and min λ -3.1 / -2.4 / -10.8 without Ka at 1 / 0.25 / 0.1 ms) and with the SL_ref / SL0 factor dropped (errors 1.2e-2 vs 1.3e-2 at 1 ms), in a scratch script with the same loop -->

In a 3D solver the same term enters the active stress as `[Ta + Ka (λ - λ_old)] f ⊗ f / |F f|`
(the docs' "Active stiffness and stable coupling" on the Models page,
https://computationalphysiology.github.io/crossbridge, from `docs/models/index.md`). A monolithic scheme instead solves the
contraction model inside the Newton iteration, from its `.ode` file ([ode-files.md](ode-files.md)).

## Where to couple

- **0D mechanics (zero-mech)**: zero-mech provides strain-energy models (Holzapfel–Ogden and
  others) and uniaxial and shear experiments; a fibre is the 0D check above. crossbridge's
  `demo/holzapfel_torord_isometric.py` and `demo/holzapfel_torord_isotonic.py` (a muscle held at
  its length and one shortening freely, RDQ18) and `demo/simple_spherical_lv.py` (a spherical
  ventricle built on zero-mech with a Windkessel from the `circulation` package, RDQ18) are
  starting points; swap in another model through `get_model`. See the zero-mech-simulation
  skill.
- **3D mechanics (fenicsx-pulse)**: `pulse.StabilizedActiveStress` takes `Ta` and `Ka`. The
  pattern with one crossbridge cell per quadrature point is fenicsx-pulse's
  [land_circulation_biv.py](https://github.com/finsberg/fenicsx-pulse/blob/main/demo/time_dependent/land_circulation_biv.py) demo (Land2017, whole-organ parameters, a BiV with a
  circulation). Its [crossbridge demos](https://github.com/finsberg/fenicsx-pulse/tree/main/demo/crossbridge) (Land2017, Lewalle2024, RDQ18, RDQ20MF) run one
  cell for the whole mesh, an isometric twitch; crossbridge's own `demo/fem.py` runs RDQ18 per mesh
  cell with plain `pulse.ActiveStress` (needs dolfinx and fenicsx-pulse, in no extra). See below
  and the pulse-simulation skill.
- **3D electromechanics (simcardemsx)**: its Ca_i-split backend takes a crossbridge model by name
  (default `"Land2017"`), with `SL_ref`, `params` and the `Ka` stabilization on by default, and
  handles the units and the troponin flux. See the simcardemsx-simulation skill.

Either way: one cell per integration point (`num_cells` = the number of quadrature points on the
process), arrays of calcium and length in the same order, and the tension written back in that
order.

### fenicsx-pulse, one cell per quadrature point

What has to line up (as in fenicsx-pulse's land_circulation_biv.py, and checked on a slab):

- `Ta`, `Ka` and the previous stretch `lmbda_prev` are `dolfinx.fem.Function`s in a quadrature
  space (`basix.ufl.quadrature_element`) of the same degree as the geometry's
  `metadata={"quadrature_degree": ...}`. `lmbda_prev` must be a `Function`, set to 1 at the start;
  `num_cells` is the length of its `x.array` (owned and ghost points).
- Hand them over with units: `pulse.StabilizedActiveStress(f0, activation=pulse.Variable(Ta_q, "kPa"),
  active_stiffness=pulse.Variable(Ka_q, "kPa"), lmbda_prev=lmbda_prev)`; the `Variable` converts
  kPa to the mechanics' units. Give the mesh's own length unit to the geometry.
- Each step, in this order: `SL = SL_ref * lmbda_prev.x.array`; `model.advance_step(dt, calcium,
  SL)` (dt in s; with `dSL` left out the model takes the velocity from the change in `SL` since the
  previous call); copy `get_active_tension()` and `get_active_stiffness() * SL_ref / SL0` into the
  two functions; solve; then `active.update_prev(problem.u)` to store the new stretch.
- Every point, ghosts included, runs the model (with the same inputs a ghost gets its owner's
  result); when averaging or summing over the mesh, count only the points of the cells the process
  owns, as the demo does (`owned_q`).
- A parameter can vary over the mesh: pass an array of one value per point (the demo gives the
  ventricles different `Tref`, interpolated into the quadrature space).
- `SL_ref` follows from the geometry: the unloaded configuration's sarcomere length for an
  unloaded mesh; for an end-diastolic mesh, unload it first (fenicsx-pulse has a prestress /
  unloading problem) or choose `SL_ref` as the end-diastolic length. With a calcium transient and
  circulation from elsewhere, expect to calibrate `Tref` (and `SL_ref`) against a target ejection
  fraction and pressure: the demo uses 160 kPa in the left ventricle. Align the calcium in time
  with the circulation model's activation (the stimulus at the time it expects the ventricles to
  contract).

On a 10 × 2 × 2 mm slab clamped at one end (Holzapfel–Ogden, 420 quadrature points, Land2017 with
the whole-organ set and `calcium_trace`, `SL_ref` = `SL0`), a 0.6 s twitch took 5 s: peak mean
`Ta` 13.5 kPa, fibre stretch down to 0.783, and the same to 1 % at `dt/2`. Without `Ka` the
stretch flipped by up to 0.4 between steps and Newton failed at about 115 ms, at `dt` 1, 0.5 and
0.1 ms alike. Flips of about 1e-4 in the stretch with `Ka` are the Newton tolerance, not the
instability.
<!-- verified: scenario script (fenicsx-pulse 0.10, dolfinx 0.11) rerun independently: with Ka 5.0 s, peak Ta 13.47 kPa at 225 ms, min mean stretch 0.7832; without Ka max |Δλ| 0.41 at 113-119 ms, solve failed at 0.12 s. dt 0.5 ms with Ka: 13.60 kPa, 0.7827; failure at 0.5 and 0.1 ms without Ka from the scenario run only -->
