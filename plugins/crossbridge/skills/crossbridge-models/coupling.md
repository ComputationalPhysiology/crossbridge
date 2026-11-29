# Coupling to a cell model and to mechanics

A contraction model sits between electrophysiology (which gives calcium) and mechanics (which gives
the sarcomere length and takes the tension). The three sides rarely agree on units:

| Quantity | Cell model (ToR-ORd, gotranx) | crossbridge | Mechanics (zero-mech, fenicsx-pulse) |
|---|---|---|---|
| time | ms | s | s (fenicsx-pulse), any (zero-mech) |
| calcium | mM (`cai`) | µM | — |
| length | — | sarcomere length, µm | stretch λ, dimensionless |
| tension | — | kPa | kPa |

None of these mismatches raises. Convert once, at the boundary, in named lines.

## Calcium from a cell model

**One way** (the tension does not change the calcium) is the simple and common case: run the
cell model as it is, convert its calcium, drive the contraction model. The cell model keeps its
own troponin buffer, so calcium is buffered once. ToR-ORd (endocardial, with dynamic chloride)
is in odezoo as CellML; make a Python module from it with gotranx (more in the odezoo-models and
gotranx-odes skills):

```bash
odezoo fetch torord_dyn_cl -o .
gotranx cellml2ode torord_dyn_cl.cellml
gotranx ode2py torord_dyn_cl.ode --scheme generalized_rush_larsen
```

Its built-in stimulus already paces at 1 Hz from t = 0 (`i_Stim_Period` 1000 ms), so it needs no
setup. Then:

```python
import numpy as np
import torord_dyn_cl as ep  # the module generated above
from crossbridge import Land2017

dt_ep = 0.05  # ms
states, parameters = ep.init_state_values(), ep.init_parameter_values()
i_cai = ep.state_index("cai")
n_beat = int(1000 / dt_ep)  # 1 Hz
cai = np.zeros(n_beat)
for beat in range(5):  # report the fifth beat
    for i in range(n_beat):
        states = ep.generalized_rush_larsen(states, (beat * n_beat + i) * dt_ep, dt_ep, parameters)
        cai[i] = states[i_cai]

dt = 1.0  # ms, the contraction model's step
t_ep = np.arange(n_beat) * dt_ep
t = np.arange(0.0, 1000.0, dt)  # start of each contraction step, ms
calcium_uM = np.interp(t, t_ep, cai) * 1000.0  # mM -> µM, held over each step

params = {"ca50_ref": 0.805, "nTm": 2.4, "kuw": 182.0, "kws": 12.0, "ku": 40.0, "Tref": 120000.0}
model = Land2017(num_cells=1, params=params)
Ta = []
for ca in calcium_uM:
    model.advance_step(dt / 1000.0, ca, 1.8)  # dt in s; SL in µm
    Ta.append(model.get_active_tension()[0])  # the tension at the end of the step
print(f"peak {max(Ta):.1f} kPa at {t[np.argmax(Ta)] + dt:.0f} ms")
```

This prints a peak of 12.7 kPa at 149 ms. For the `dt/2` check, change `dt`: the calcium is
interpolated to the new steps (0.5 ms: 12.67 kPa at 148.5 ms). With Land2017's default (skinned-cell) parameters the
same transient gives 0.03 kPa, and with the calcium left in mM, 0.002 kPa
([models.md](models.md), [gotchas.md](gotchas.md)). The cell model's step (0.05 ms) and the
contraction model's (1 ms) need not match; hold the calcium over a contraction step.
<!-- verified: the commands and the block above, run as written: peak 12.7 kPa at 149 ms, 12.67 at 148.5 ms with dt = 0.5; defaults 0.03 kPa; calcium in mM 0.002 kPa (default parameters, SL 2.2). The SL 1.8 here is a fixed, isometric length; with mechanics it becomes λ × SL_ref -->

**Two way** (tension and calcium interact; needed when troponin buffering should follow the
contraction model's state, or for length-dependent calcium) moves troponin to the contraction
model:

1. Remove troponin from the cell model's calcium buffer (in ToR-ORd, the `trpnmax` term of
   `Bcai`).
2. Add the troponin flux back to its calcium equation, computed from crossbridge:
   `J_TRPN = model.get_calcium_binding_rate() * trpnmax / 1000` in mM/ms (`trpnmax` 0.07 mM in
   ToR-ORd; the rate is a fraction per second, hence the 1000).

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
segregated scheme the term only has to be about the right size: leaving the factor out kept the
fibre below stable with a similar error. It matters where `Ka` is used as the derivative of the
tension, such as a Newton tangent in a monolithic scheme. A 0D check, an unloaded fibre with
passive stiffness `E`:

```python
import numpy as np
from crossbridge import Land2017

E, SL_ref, dt = 20.0, 2.0, 1e-3  # kPa, µm, s
params = {"ca50_ref": 0.805, "nTm": 2.4, "kuw": 182.0, "kws": 12.0, "ku": 40.0, "Tref": 120000.0}
model = Land2017(num_cells=1, params=params)
SL0 = Land2017.default_parameters()["SL0"]
lam, lam_old = 1.0, 1.0
for ca in calcium_uM[:500]:  # the ToR-ORd transient above, one value per ms
    model.advance_step(dt, ca, lam * SL_ref, (lam - lam_old) * SL_ref / dt)
    Ta = model.get_active_tension()[0]
    Ka = model.get_active_stiffness()[0] * SL_ref / SL0
    lam_old = lam
    lam = (E - Ta + Ka * lam) / (E + Ka)  # solves E (lam - 1) + Ta + Ka (lam - lam_old) = 0
```

Measured on this fibre over 500 ms: without the `Ka` term the stretch flips direction hundreds of
times and goes negative at `dt` = 1, 0.25 and 0.1 ms alike (worst at 0.1 ms); with it, it shortens
smoothly to λ = 0.787 and converges at first order (error 7.3e-3, 1.8e-3, 4.6e-4 against a
0.05 ms reference). RDQ18 has `Ka` = 0 and needs no stabilization, but it also has no
force–velocity behaviour.
<!-- verified: the block above run after the one-way block, min λ 0.786; the sweep over dt with the Ka term dropped, and with the SL_ref / SL0 factor dropped (errors 6.3e-3 vs 7.3e-3 at SL_ref 2.0, 1 ms), in a scratch script with the same loop -->

In a 3D solver the same term enters the active stress as `[Ta + Ka (λ - λ_old)] f ⊗ f / |F f|`
(the docs' "Active stiffness and stable coupling" on the Models page,
https://computationalphysiology.github.io/crossbridge, from `docs/models/index.md`). A monolithic scheme instead solves the
contraction model inside the Newton iteration, from its `.ode` file ([ode-files.md](ode-files.md)).

## Where to couple

- **0D mechanics (zero-mech)**: a fibre or a spherical ventricle with a strain-energy model;
  crossbridge's `demo/holzapfel_torord_isometric.py` and `demo/holzapfel_torord_isotonic.py` are
  starting points. See the zero-mech-simulation skill.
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
  SL)` (dt in s); copy `get_active_tension()` and `get_active_stiffness() * SL_ref / SL0` into the
  two functions; solve; then `active.update_prev(problem.u)` to store the new stretch.

On a 10 × 2 × 2 mm slab clamped at one end (Holzapfel–Ogden, 420 quadrature points, Land2017 with
the whole-organ set and `calcium_trace`, `SL_ref` = `SL0`), a 0.6 s twitch took 5 s: peak mean
`Ta` 13.5 kPa, fibre stretch down to 0.783, and the same to 1 % at `dt/2`. Without `Ka` the
stretch flipped by up to 0.4 between steps and Newton failed at about 115 ms, at `dt` 1, 0.5 and
0.1 ms alike. Flips of about 1e-4 in the stretch with `Ka` are the Newton tolerance, not the
instability.
<!-- verified: scenario script (fenicsx-pulse 0.10, dolfinx 0.11) rerun independently: with Ka 5.0 s, peak Ta 13.47 kPa at 225 ms, min mean stretch 0.7832; without Ka max |Δλ| 0.41 at 113-119 ms, solve failed at 0.12 s. dt 0.5 ms with Ka: 13.60 kPa, 0.7827; failure at 0.5 and 0.1 ms without Ka from the scenario run only -->
