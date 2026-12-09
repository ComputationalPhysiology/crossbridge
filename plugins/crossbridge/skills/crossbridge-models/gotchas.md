# Gotchas

Each entry: what happens, why, what to do instead. The comment under each says how it was
checked (crossbridge 0.6–0.7 with numba, gotranx 2.10–2.11, Linux).

## A flat line: calcium in mM

**What happens:** the tension barely rises: a peak of 0.002 kPa where 4.8 kPa was expected.
**Why:** crossbridge takes calcium in µM; most cell models give it in mM. Nothing checks the
magnitude.
**Do instead:** multiply by 1000 at the boundary, and convert ms to s there too.
<!-- verified: Land2017, calcium_trace (µM) at SL 2.2: peak 4.80 kPa; the same transient × 1e-3: 0.0019 kPa. A generated ToR-ORd's cai left in mM: 0.002 kPa -->

## Almost no tension from a physiological transient: skinned-cell defaults

**What happens:** Land2017 driven by an intact cell's calcium transient peaks at a few tenths of a
kPa or less; Lewalle2024 with `calcium_trace` (peak 1.1 µM) at 0.001 kPa.
**Why:** both models' defaults are calibrations to skinned cells, which need several µM of calcium
(Land2017 `ca50_ref` 2.5 µM; Lewalle2024 half activation at 5.6 µM). An intact cell's calcium
peaks below 1 µM.
**Do instead:** for Land2017 use an intact-muscle set, `Land2017.torord_land_parameters()` for
calcium from ToR-ORd or ORd, `Land2017.whole_organ_parameters()` to reproduce Land et al.
([models.md](models.md)); with another cell model, check the twitch and calibrate. For
Lewalle2024, calibrate and say so. Check the peak tension against what the user expects before
building on it.
<!-- verified: calcium_trace(t, c0=0.08, cmax=0.5) after 1 s at 0.08 µM, SL 1.8 / 2.2: defaults 0.073 / 0.26 kPa, torord_land_parameters() 21.7 / 118, whole_organ_parameters() 13.3 / 151. A generated ToR-ORd's transient (peak 0.38 µM): defaults 0.03 / 0.12 kPa. Lewalle2024 steady 1 µM 0.002 kPa, 5 µM 9.0 kPa (SL 2.2) -->

## `Ta_max` does nothing, or the "kPa" are fractions

**What happens:** `Land2017(1, Ta_max=1000.0)` gives the same tension as the default. Rice2008
peaks at 0.40 "kPa".
**Why:** only RDQ18, Rice2008 and Tran2010 use `Ta_max`; the others compute tension from their own
parameters (`Tref`, `a_XB`, `kstiff1`/`kstiff2`, `K_myo`/`rho_myo`). Rice2008 and Tran2010 return the
paper's normalized force × `Ta_max`, default 1.0.
**Do instead:** scale the model's own parameter, or pass `Ta_max` in kPa to RDQ18, Rice2008,
Tran2010 ([models.md](models.md)).
<!-- verified: Land2017 with Ta_max=1000 at 2 µM, 0.5 s: 39.1 kPa, as with the default; Rice2008 twitch peak 0.404 with the default, 83 at 2 µM with Ta_max=100 -->

## A misspelled parameter (crossbridge 0.6)

**What happens:** with crossbridge 0.6, `Land2017(1, params={"Tref_typo": 1.0})` runs with the
default `Tref` and no warning. crossbridge 0.7 raises `ValueError` naming the key and the
parameters it is close to.
**Why:** 0.6's models update their parameter dictionary with whatever keys they get.
**Do instead:** copy keys from `default_parameters()`, and on 0.6 check before construction:
`set(params) <= set(Land2017.default_parameters())`.
<!-- verified: 0.6: Land2017(1, params={"Tref_typo": 1.0}) constructs without error; 0.7: ValueError "Land2017 has no parameter 'Tref_typo'", for every registered model (tests/test_inputs.py) -->

## The first beat is wrong: a start-up transient

**What happens:** the first twitch after constructing a model (or after `reset()`) differs from
the following ones: Land2017 with `torord_land_parameters()` on a cell model's calcium that rises
at once is 4–7 % stronger on the first beat and peaks earlier.
**Why:** `reset()` starts from a fixed state (troponin at the diastolic calcium `Ca0`, no
crossbridges attached, Land2017's tropomyosin fully unblocked) rather than the periodic state,
and with that set's slow `ku` (40/s) it takes ~300 ms to settle. A `dt/2` check cannot show this:
both runs share it.
**Do instead:** run the contraction model through every beat of the cell model, or 1 s at the
diastolic calcium before the first, and report a beat that no longer changes.
<!-- verified: Land2017 torord_land_parameters, generated ToR-ORd's beat-5 calcium repeated, SL 1.8: 12.66 kPa at 149 ms on the first pass, 12.19 kPa at 152 ms from the second on; coupled through all five beats, 13.06 then 12.17-12.22 kPa. Defaults and whole_organ_parameters (ku 1000/s) change < 0.1 % between beats -->

## The coupled stretch oscillates: segregated coupling without `Ka`

**What happens:** in a staggered EP–contraction–mechanics loop the stretch flips sign from step to
step, goes non-physical, and gets worse as `dt` shrinks.
**Why:** with the tension held as a dead load the scheme is unstable whenever the active stiffness
exceeds the passive one (Regazzoni & Quarteroni 2020).
**Do instead:** add `Ka × (λ_new - λ_old)` to the active tension in the mechanics solve
([coupling.md](coupling.md)), or let simcardemsx's backend do it.
<!-- verified: unloaded 0D fibre, E = 20 kPa, SL_ref 2.0, Land2017 torord_land_parameters on calcium_trace(t, c0=0.08, cmax=0.5), 500 ms: without Ka, 346 / 1332 / 3458 direction flips and min λ -3.1 / -2.4 / -10.8 at dt 1 / 0.25 / 0.1 ms; with Ka, min λ 0.747, error 1.3e-2 / 2.9e-3 / 7.4e-4. The same with a generated ToR-ORd's calcium: 428 / 1604 / 4604 flips without Ka -->

## Calcium buffered twice, or not at all

**What happens:** a two-way coupled model gives a calcium transient that is too small and slow
(twice) or too large and fast (never), with no error.
**Why:** troponin binds calcium. A cell model with its own troponin buffer plus a contraction model
whose binding flux is fed back counts it twice; a cell model with troponin removed and no flux
fed back counts it never.
**Do instead:** one way: leave the cell model alone and do not feed anything back. Two way:
remove the cell model's troponin buffer and add `J_TRPN = get_calcium_binding_rate() * trpnmax / 1000`
(mM/ms) to its calcium equation ([coupling.md](coupling.md)).
<!-- verified: not run; from docs/models/index.md ("Calcium buffering"), simcardemsx.units.troponin_flux (0.3.0) and the ToR-ORd-Land .ode in zero-mech's examples (dcai_dt = Bcai*(... - J_TRPN), J_TRPN = dCaTrpn_dt*trpnmax, troponin removed from Bcai); the rate's unit (per s) checked in base.py -->

## RDQ18 is slow and has no force–velocity response

**What happens:** a mesh simulation with RDQ18 crawls; a shortening muscle loses no force.
**Why:** RDQ18 has 2176 states per cell and an explicit 25 µs sub-step; its `Ka` is identically
zero (no strain-rate feedback).
**Do instead:** Land2017 for meshes and for anything with shortening (or Lewalle2024, Rice2008,
Tran2010; [models.md](models.md)); RDQ18 for its own physics (cooperativity along the filament)
on few cells.
<!-- verified: 1000 cells, one 1 ms step: RDQ18 1.8-14 s (varies between calls), Land2017 0.66 ms; RDQ18 get_active_stiffness() is 0 throughout a twitch -->

## The installed version looks wrong

**What happens:** `crossbridge.__version__` reports an old release, or a model the docs list is
missing from `MODEL_REGISTRY`.
**Why:** the version comes from the installed metadata, not the code: a checkout on `PYTHONPATH`
reports the installed release's version. Separately, a dependent package can have pulled in an
old crossbridge.
**Do instead:** check by feature (`sorted(crossbridge.MODEL_REGISTRY)`), and upgrade after asking
if a model is missing ([install.md](install.md)).
<!-- verified: with crossbridge 0.3.4 installed and src/ of 0.6.0 on PYTHONPATH, __version__ printed 0.3.4 while MODEL_REGISTRY had nine models; 0.3.4 alone has four -->

## NaN calcium, NaN tension (crossbridge 0.6)

**What happens:** with crossbridge 0.6 a NaN in the calcium array (a cell model that blew up, an
interpolation off the end) becomes a NaN tension with no error. crossbridge 0.7 raises
`ValueError` before the state changes, naming the input and the first cells.
**Why:** 0.6 does not check its inputs.
**Do instead:** on 0.6, check the inputs with `numpy.isfinite` in a coupled loop and stop at the
first non-finite value; on 0.7, let the error stop the loop and look at the cell model.
<!-- verified: 0.6: Land2017 advance_step(1e-3, nan, 2.2) gives Ta = nan without a warning; 0.7: ValueError for a non-finite Ca, SL or dSL in every registered model, state unchanged (tests/test_inputs.py) -->

## Code from an `.ode` file starts from the wrong state after a parameter change

**What happens:** generated code with changed calcium-sensitivity parameters starts away from rest
and shows a transient the class does not.
**Why:** a file's computed initial state (CaTRPN at the diastolic calcium) is written as the
number for the default parameters.
**Do instead:** set the state yourself (`init_state_values(CaTRPN=...)`) or start from a class's
`get_state()` ([ode-files.md](ode-files.md)).
<!-- verified: land2017.ode line 44-45 writes CaTRPN = 0.0015974... with the formula for ca50_ref 2.5 in a comment; init_state_values(CaTRPN=0.2) sets it -->

## Generated code at 1 ms with a first-order scheme is 12 % off

**What happens:** code generated from a `.ode` file with `generalized_rush_larsen` and stepped at
the Land family's 1 ms disagrees with the class by 12 % of the peak.
**Why:** the class sub-steps with its own accurate integrator; a first-order scheme at 1 ms does
not. (The docs' remark that gotranx's schemes are first order predates gotranx's second-order
schemes.)
**Do instead:** generate with `rush_larsen_2` (0.46 % at 1 ms; gotranx 2.10 or later) or use a
smaller step.
<!-- verified: Land2017, calcium_trace, SL 2.2, 0.6 s: generalized_rush_larsen 12.5 % / 1.2 % at 1 / 0.1 ms; rush_larsen_2 0.46 % / 0.04 %; coupled form (inputs as missing variables) with rush_larsen_2 peak 4.800 vs class 4.803 -->

## A figure script runs and produces nothing

**What happens:** `python demo/reproduce_figures.py` or `demo/reproduce_figures_rdq20mf.py`
finishes without a figure on a machine without a display.
**Why:** those two save only with `--save` and otherwise call `plt.show()`. Every other figure
script (the documentation's pages) always saves its PNGs and also shows them.
**Do instead:** pass `--save` to those two; the PNGs land in the current folder.
<!-- verified: reproduce_figures_land2017.py with MPLBACKEND=Agg wrote its four PNGs; --save in the __main__ of reproduce_figures.py and reproduce_figures_rdq20mf.py only -->
