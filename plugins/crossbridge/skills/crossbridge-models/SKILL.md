---
name: crossbridge-models
description: Choose, run and couple cardiac myofilament contraction (active tension) models with crossbridge, nine reduced-order models behind one interface (Land2017, Lewalle2024, Rice2008, Tran2010, Tewari2016, Marzban2020, Musgrave2025, RDQ18, RDQ20MF). Picks a model by species, tissue, features and cost; runs twitches, force-calcium curves, length steps and the papers' figures; couples a model to a cell model's calcium transient (units, troponin buffering) and to 0D or 3D mechanics (zero-mech, fenicsx-pulse, simcardemsx) with the active stiffness that keeps a segregated scheme stable; and generates code from the models' gotranx .ode files. Use when the user wants active tension from calcium, a contraction model for electromechanics, a comparison of crossbridge models, or help with Ta, Ka, sarcomere length or calcium units in a coupled simulation.
---

# Cardiac contraction models with crossbridge

crossbridge turns an intracellular **calcium** concentration and a **sarcomere length** into an
**active tension** `Ta` (and, for most models, a passive tension). Nine published models share
one interface, so a coupling loop written for one works for all:

```python
from crossbridge import get_model

ModelClass = get_model("Land2017")
model = ModelClass(num_cells=100, params={"Tref": 120000.0})
model.advance_step(1e-3, 1.0, 2.2)  # dt [s], calcium [µM], sarcomere length [µm]
Ta = model.get_active_tension()  # [kPa], one value per cell
Ka = model.get_active_stiffness()  # [kPa per unit SL/SL0]
```

Each instance holds `num_cells` independent cells (integration points, in a mechanics solver),
vectorized with NumPy. **Units: seconds, µM, µm, kPa**, which differ from most cell models (ms,
mM). Docs: https://computationalphysiology.github.io/crossbridge, source
https://github.com/ComputationalPhysiology/crossbridge.

Your job: find out what the user wants the tension for, agree on a model, its parameters and how it
gets its calcium and length, build it as a script, and check it before handing it over. Work
through the five steps below in order. Ask **one question at a time** (use your agent's question
tool if it has one, otherwise ask in plain text).

Reference files (read when a step needs them):

- [install.md](install.md) — installing crossbridge and the optional pieces
- [models.md](models.md) — the nine models: species, features, parameters, cost, how they scale
  tension
- [experiments.md](experiments.md) — twitches, force–calcium curves, length changes, prescribed
  calcium transients, the papers' figures
- [coupling.md](coupling.md) — calcium from a cell model, length from mechanics, active stiffness,
  troponin buffering, zero-mech, fenicsx-pulse and simcardemsx
- [ode-files.md](ode-files.md) — the models as gotranx `.ode` files: generating code, inputs,
  schemes
- [gotchas.md](gotchas.md) — things that go wrong, and settings that work better

## Step 1: Check the environment

```bash
python -c "import crossbridge; print(crossbridge.__version__, sorted(crossbridge.MODEL_REGISTRY))"
```

- **Version.** This skill describes crossbridge 0.6, with nine models. What counts is the list:
  `__version__` comes from the installed package metadata and can be stale for an editable or a
  source checkout. If a model the plan needs is missing, or the import fails, see
  [install.md](install.md).
- Later, check only what the plan needs: numba for many cells (`python -c "import numba"`, the
  `fast` extra: about 7× faster for Land2017 and Lewalle2024, 4× for Rice2008 and Tran2010, no
  change for the others), gotranx and a cell model for a calcium
  transient from electrophysiology, zero-mech for 0D mechanics, dolfinx with fenicsx-pulse or
  simcardemsx for 3D, matplotlib for figures.
- **Never install anything without asking.** Show the command and let the user run or approve it.

## Step 2: Interview the user

Ask one question at a time, multiple choice with an "other" option, and say why it matters when that
is not obvious. Skip a topic the user already answered (confirm instead), and one whose answer would
not change what you propose. Topics, in order:

1. **Goal** — a standalone experiment (twitch, force–calcium curve, length step, a paper's figure;
   [experiments.md](experiments.md)); driving a model from a cell model's calcium; active tension
   for 0D or 3D mechanics ([coupling.md](coupling.md)); or code from the `.ode` files for another
   solver or language ([ode-files.md](ode-files.md)).
2. **Tissue** — species (human, rat, guinea pig), ventricle or atrium, and whether metabolites
   (MgATP, MgADP, Pi, pH), temperature or a diabetic parameter set matter. This narrows the model
   ([models.md](models.md)).
3. **Calcium** — a prescribed transient (`calcium_trace`, `janssen_calcium`, `rice_calcium`,
   `musgrave_calcium`), a constant level (steady state), or a cell model (which one, and whether
   the tension should feed back on its calcium).
4. **Length** — fixed (isometric: at which sarcomere length? Land2017's twitch is nine times
   larger at 2.2 µm than at 1.8 µm), prescribed in time, or computed by a mechanics model, with the
   sarcomere length at the mechanics' reference configuration (`SL_ref`).
5. **Scale** — how many cells (one, a parameter sweep, or the integration points of a mesh) and how
   much simulated time. Costs differ by over 1000× between models ([models.md](models.md)).

## Step 3: Propose alternatives

Present **2–3 approaches with trade-offs and a recommendation**. Typical axes:

- **The model** ([models.md](models.md)), by tissue, features and cost per 1 ms step at 1000 cells
  (numba installed). For a mesh only two are practical, Land2017 (0.7 ms) and Lewalle2024
  (2.2 ms), and Lewalle2024 has no intact-cell parameter set: offer Land2017 unless the question
  needs another model's physiology. For few cells, also Rice2008 3.7 ms and Tran2010 3.9 ms (rat,
  guinea pig), RDQ20MF 15 ms, Musgrave2025 37 ms (human atrium), Marzban2020 56 ms and
  Tewari2016 160 ms (rat, metabolites), RDQ18 1.8 s.
- **Parameters**: the published defaults are, for Land2017 and Lewalle2024, a calibration to
  skinned cells, which gives almost no tension with an intact cell's calcium transient. For
  Land2017 with calcium from ToR-ORd, recommend the ToR-ORd-Land set (the values the two were
  coupled with); to reproduce Land et al.'s whole-organ results, their Table B set
  ([models.md](models.md)).
- **Coupling to mechanics** ([coupling.md](coupling.md)): segregated with the active stiffness
  `Ka` (stable, first order, what simcardemsx does) vs segregated without it (oscillates:
  measured stretch going negative at every `dt` from 1 to 0.1 ms) vs monolithic through the
  `.ode` file (one Newton solve, more work to set up).
- **Feedback on calcium**: one way (the cell model keeps its own troponin buffer; simplest) vs two
  way (troponin moved to the contraction model, its binding flux returned to the cell model).
- **Class or generated code** ([ode-files.md](ode-files.md)): the class (tested, its own
  sub-stepping) vs gotranx-generated code (C, other languages, UFL, or a single ODE system with the
  cell model), where `rush_larsen_2` at 1 ms is 0.5 % from the class and
  `generalized_rush_larsen` 12 %.

Then **summarise the plan** in a few lines (model and parameter set, calcium source and units,
length and `SL_ref`, coupling, number of cells, `dt`, simulated time, expected run time) and get
an explicit yes before writing code.

## Step 4: Build

Write a script the user can rerun. A twitch at fixed length:

```python
import numpy as np
from crossbridge import Land2017, calcium_trace

dt = 1e-3  # s
t = np.arange(0.0, 1.0, dt)
calcium = calcium_trace(t)  # µM
model = Land2017(num_cells=1)
Ta = np.zeros_like(t)
for i, ca in enumerate(calcium):
    model.advance_step(dt, ca, 2.2)
    Ta[i] = model.get_active_tension()[0]
print(f"peak {Ta.max():.2f} kPa at {(t[Ta.argmax()] + dt) * 1e3:.0f} ms")  # Ta[i] is at t[i] + dt
```

- Read the signature and docstring of anything you call in the installed version
  (`python -c "import crossbridge, inspect; print(inspect.signature(crossbridge.Land2017.advance_step))"`),
  and the model's `default_parameters()`.
- Convert at the boundary, once, in named lines: calcium mM → µM (× 1000), time ms → s
  (÷ 1000), stretch → sarcomere length (× `SL_ref`).
- Keep `params` keys exactly as `default_parameters()` spells them: a misspelled key is ignored
  without a word ([gotchas.md](gotchas.md)).
- `advance_step` takes any `dt`; the models sub-step internally. 1 ms is a good default for a
  coupled loop.
- Pass arrays of length `num_cells` (or scalars) for calcium and length; get arrays back.
- For a sweep (lengths, calcium levels, parameters), put every case in one instance as separate
  cells rather than looping over instances.

## Step 5: Check, then hand over

1. **It contracts.** `Ta` rises after the calcium does, peaks and relaxes; values are finite.
   Reference points: Land2017 with the ToR-ORd-Land set on ToR-ORd's calcium peaks at 12.7 kPa
   at SL 1.8 µm and 111 kPa at 2.2 µm (isometric); a shortening tissue develops less. A peak of a
   few hundredths of a kPa means calcium in the wrong units or a skinned-cell calibration;
   Rice2008 and Tran2010 return fractions of `Ta_max` (about 0.3–0.4 with the default 1).
2. **The time step.** Run once more at `dt/2` (interpolate a sampled calcium trace to the new
   steps) and compare the peak tension and its time. The classes converge fast (Land2017 on a
   ToR-ORd transient: 12.66 and 12.67 kPa at 1 and 0.5 ms); a coupled scheme converges at first
   order, so its error is about twice the change.
3. **The physics.** Tension rises with sarcomere length (length-dependent activation). For a
   coupled model: the mechanics solve converges at every step, the stretch stays positive and
   moves smoothly (step-to-step flips of the size of the solver tolerance are noise; flips of
   1e-2 or more that grow are the instability), and the calcium transient keeps its shape
   (buffering counted once, [coupling.md](coupling.md)).
4. **Hand over**: the script, the run time, the model and parameter set (and why), the units at
   each boundary, `SL_ref`, the coupling scheme, the `dt` checked, and what to change next.

## Related skills

- **gotranx-odes** — generating a cell model's code, or the contraction model's from its `.ode`
  file; otherwise see https://finsberg.github.io/gotranx.
- **odezoo-models** — finding and fetching a published cell model (ToR-ORd and others); otherwise
  see https://computationalphysiology.github.io/odezoo.
- **zero-mech-simulation** — 0D mechanics (a fibre, a ventricle); otherwise see
  https://computationalphysiology.github.io/zero-mech.
- **pulse-simulation** and **simcardemsx-simulation** — 3D mechanics and electromechanics;
  otherwise see https://computationalphysiology.github.io/fenicsx-pulse and
  https://computationalphysiology.github.io/simcardemsx.

Use a related skill if it is available; if not, follow the link.

## Ground rules

- **Do not invent API or parameters.** Check names in the installed crossbridge;
  `default_parameters()` lists every parameter a model takes.
- **State the units at every boundary** (calcium, time, length, tension).
- **Say which parameter set** you use and where it comes from.
- Top pitfalls (all in [gotchas.md](gotchas.md)): calcium in mM giving a flat line; skinned-cell
  defaults giving almost no tension; `Ta_max` ignored by six models; a misspelled `params` key
  ignored; segregated coupling without `Ka` oscillating; troponin buffered twice or not at all.
