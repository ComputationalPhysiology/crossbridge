# The models

Every model is a `CardiacActivationModel` and is built the same way,
`ModelClass(num_cells, Ta_max, params)`, either by class (`from crossbridge import Land2017`) or by
name (`get_model("Land2017")`, the keys of `MODEL_REGISTRY`). Each model's page in the docs
(https://computationalphysiology.github.io/crossbridge, from `docs/models/`) has its background, references and what does and does not reproduce from its
paper.

## Choosing

| Model | Tissue | What it adds | `.ode` | Cost* | Twitch peak** |
|---|---|---|---|---|---|
| `Land2017` | human ventricle | troponin, tropomyosin, distortion-decay crossbridges; ad hoc length-dependent activation | yes | 0.7 ms | 4.8 kPa |
| `Lewalle2024` | human ventricle | Land2017 with myosin OFF-state force feedback instead of the ad hoc length dependence | yes | 1.9 ms | 0.001 kPa |
| `Rice2008` | rat (`rabbit_parameters()` for rabbit) | cooperative thin filament, strain-carrying crossbridges, temperature | yes | 3.7 ms | 0.40 × `Ta_max` |
| `Tran2010` | guinea pig | Rice2008 with MgATP, MgADP, Pi and pH | yes | 3.8 ms | 0.31 × `Ta_max` |
| `Tewari2016` | rat | strain-dependent, metabolite-sensitive crossbridge cycle, temperature | yes | 160 ms | 8.9 kPa |
| `Marzban2020` | rat | Tewari2016 with a cooperative thin filament and a myosin OFF state | yes | 56 ms | 37.8 kPa |
| `Musgrave2025` | human atrium (`diabetic_parameters()` for the diabetic group) | ATP- and Pi-sensitive crossbridges under Land2017's thin filament | yes | 45 ms | 20.9 kPa |
| `RDQ20MF` | not stated in the docs | RDQ18's thin filament with mean-field crossbridge cycling | yes | 10 ms | 107 kPa |
| `RDQ18` | not stated in the docs | spatially explicit thin filament (2176 states); no strain-rate feedback (`Ka` = 0) | no | 2–14 s | 42 kPa |

\* Wall time of one `advance_step(1e-3, ...)` for 1000 cells, numba installed (RDQ18's varies
from call to call). Without numba Land2017 and Lewalle2024 take about 8–9× longer and Rice2008
and Tran2010 about 4–6×; the others do not use it. Above about 1000 cells the cost grows roughly
linearly; at 31 920 cells (a mesh's points on one process) one call takes Land2017 22 ms,
Lewalle2024 71 ms, Rice2008 106 ms, Tran2010 103 ms, RDQ20MF 0.36 s, Musgrave2025 1.5 s.
\** Default parameters, `calcium_trace(t)` (peak 1.1 µM), sarcomere length 2.2 µm, 1 ms steps.
These are not comparable across models: each is calibrated to its own data and calcium.
<!-- verified: cost: median of 20 timed advance_step(1e-3) calls after a warm-up (RDQ18: 2-8 calls, 1.8-14 s), 1000 cells, Ca 1 µM, SL 2.2; CROSSBRIDGE_NO_NUMBA=1 for the no-numba factors; 31 920 cells: mean of 3 calls. Peaks: each model's default parameters over 1 s of calcium_trace at 1 ms steps -->

Rules of thumb:

- **A mesh** (thousands of integration points per process): Land2017 for a human ventricle (the
  fastest, with intact parameter sets; what simcardemsx and fenicsx-pulse use); Lewalle2024
  costs three times as much and needs calibrating first; Rice2008 or Tran2010 for rat, rabbit or
  guinea pig. RDQ18 at 30 000 points would take minutes per 1 ms step.
- **Human ventricle**: Land2017 (the default of simcardemsx's crossbridge backend) or
  Lewalle2024 (length dependence from a mechanism, not a fit; no intact parameter set).
- **Metabolites or energetics** (ischemia, heart failure, ATP turnover): Tran2010 (fast),
  Marzban2020 or Tewari2016 (rat), Musgrave2025 (human atrium).
- **Force–velocity behaviour matters** (shortening, work loops): anything but RDQ18, whose `Ka` is
  identically zero.
- **Comparing models**: put them through the same protocol with `get_model` and compare
  normalized curves (peak-normalized tension, time to peak, relaxation), not absolute kPa.

## How tension is scaled: `Ta_max`

Every constructor takes `Ta_max`, but only three use it:

- `RDQ18` (default 100): `Ta = Ta_max ×` the fraction of permissive units.
- `Rice2008`, `Tran2010` (default 1.0): the paper's normalized force × `Ta_max`. With the default
  the "tension" is a fraction (about 0.3–0.4 at the twitch above), not kPa. Pass `Ta_max` in kPa
  to get kPa.
- All the others compute tension from their own parameters and **ignore** `Ta_max`: `Tref`
  (Land2017, Lewalle2024, in Pa), `a_XB` (RDQ20MF), `kstiff1`/`kstiff2` (Tewari2016, Marzban2020),
  `K_myo`/`rho_myo` (Musgrave2025). Scale those to change the tension.

## Parameters

`ModelClass.default_parameters()` returns every parameter with its default; `params={...}`
overrides any of them, with a scalar or an array of one value per cell. A key that is not one of
the model's parameters raises `ValueError` in crossbridge 0.7 (0.6 ignores it silently): copy keys
from `default_parameters()`.

```python
from crossbridge import Land2017, Musgrave2025, Rice2008

print(Land2017.default_parameters())
diabetic = Musgrave2025(num_cells=1, params=Musgrave2025.diabetic_parameters())
rabbit = Rice2008(num_cells=1, Ta_max=100.0, params=Rice2008.rabbit_parameters())
intact = Land2017(num_cells=1, params=Land2017.whole_organ_parameters())
```

Units of parameters follow the classes: s, µM, µm; Land2017's and Lewalle2024's stresses (`a`,
`Tref`) in Pa, their outputs in kPa; metabolites (`MgATP`, `MgADP`, `Pi`) in mM.

### Land2017 with an intact cell's calcium

Land2017's defaults are its calibration to skinned human cells (`ca50_ref` 2.5 µM, `Tref`
40.5 kPa). An intact cell's calcium transient peaks well below that (0.3–0.6 µM in human models
and measurements), and gives a few tenths of a kPa. Two intact-muscle sets ship with the class
(crossbridge 0.7; with 0.6, pass the values listed in their docstrings as `params`):

- `Land2017.whole_organ_parameters()`: Land et al.'s Table B "whole organ model" column
  (`ca50_ref` 0.805 µM, `nTm` 5, `kuw` 182/s, `kws` 12/s, `Tref` 120 kPa), fitted to a human
  transient peaking at about 0.6 µM. To reproduce the paper's intact results.
- `Land2017.torord_land_parameters()`: the same with `nTm` 2.4 and `ku` 40/s, Margara et al.
  (2021)'s recalibration for the ToR-ORd and ORd cell models' calcium (the Land values of their
  ToR-ORd-Land model). When the calcium comes from one of those models.

```python
from crossbridge import Land2017

model = Land2017(num_cells=2, params=Land2017.torord_land_parameters())
for _ in range(1000):  # 1 s at the diastolic calcium: past the start-up transient
    model.advance_step(1e-3, 0.08, [1.8, 2.2])
```

On `calcium_trace(t, c0=0.08, cmax=0.5)` after that settling, at SL 1.8 / 2.2 µm:
`torord_land_parameters()` 21.7 / 118 kPa, `whole_organ_parameters()` 13.3 / 151 kPa, defaults
0.07 / 0.26 kPa.
<!-- verified: the block above, then 1 s of calcium_trace(t, c0=0.08, cmax=0.5) at 1 ms steps at SL 1.8 and 2.2; peaks 21.73 / 118.40, 13.26 / 151.15, 0.073 / 0.260 kPa; parameter values checked against Land et al. 2017 Table B and the Land block of a ToR-ORd-Land .ode (cat50_ref 0.805, ntm 2.4, ku 0.04/ms, kuw 0.182/ms, kws 0.012/ms, Tref 120 kPa) -->
With calcium from any other cell model neither set is calibrated to it: check the twitch against
the user's targets (Land et al. used a time to peak of 147–172 ms and 50 % relaxation in
109–125 ms, from the calcium upstroke), refit `nTm` and `ku` if needed, and say which you did.
The steep length dependence is Land2017's: `Lambda = SL / SL0` with `SL0` 1.8 µm, and activation
grows with `Lambda` up to 1.2 (SL 2.16 µm), where the class clamps it. So the sarcomere length
the mechanics calls its reference (`SL_ref`, [coupling.md](coupling.md)) is as much a parameter as
`Tref`: choose it and say so. ToR-ORd-Land was calibrated at `Lambda` = 1 (`SL_ref` = `SL0`).

Lewalle2024's defaults are skinned-cell values too (`pCa50ref` 5.25, half activation at 5.6 µM):
a 1.1 µM transient gives 0.001 kPa, steady 5 µM about 9 kPa (SL 2.2 µm). Its demo drives twitches with a
5 µM peak. There is no intact set in the package; calibrate one (lower `pCa50ref`'s
half-activation calcium) and check it against the data the user cares about.

### Metabolites that change during a run

Tewari2016, Marzban2020, Musgrave2025 and Tran2010 take their metabolites (`Model.METABOLITES`, of
`MgATP`, `MgADP`, `Pi` and `pH`) as parameters, fixed when the model is built, and `set_metabolites`
changes them from the next step on, the state untouched: a number, or one value per cell (regional
ischemia). The model then runs as one built with them; Tran2010's quiescent state follows only at
`reset()`. The other models raise `ValueError` for any metabolite.

```python
model = Musgrave2025(num_cells=3)
model.set_metabolites(Pi=[1.0, 10.0, 20.0], MgATP=4.0)
```

## Outputs

| Method | Meaning | Units |
|---|---|---|
| `get_active_tension()` | active tension `Ta` | kPa (× `Ta_max` for RDQ18, Rice2008, Tran2010) |
| `get_active_stiffness()` | `Ka`, the change of `dTa/dt` with the stretch rate | kPa per unit `Lambda = SL/SL0` |
| `get_passive_tension()` | passive (titin, collagen) tension, all but RDQ18 and RDQ20MF | kPa |
| `bound_calcium_fraction()` | troponin occupancy | fraction |
| `get_calcium_binding_rate()` | its mean rate of change over the last step | fraction per s |
| `get_state()` / `set_state(state)` | the whole state, for checkpoints and length-step protocols | dict |
| `reset()` | back to the initial state | — |

`get_passive_tension()` is the model's own passive element (Land2017's spring-dashpot, for
instance). A mechanics model with its own passive law (Holzapfel–Ogden and the like) already has
the passive stress: use the active tension alone there, not both.

`RDQ18.advance_ODE` is that model's original entry point; use `advance_step` so the model can be
swapped.
