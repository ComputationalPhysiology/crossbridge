# Gotchas

Each entry: what happens, why, what to do instead. The comment under each says how it was
checked (crossbridge 0.6.0 with numba, gotranx 2.10, Linux).

## A flat line: calcium in mM

**What happens:** the tension barely rises: a peak of 0.002 kPa where 4.8 kPa was expected.
**Why:** crossbridge takes calcium in µM; cell models (ToR-ORd and most gotranx models) give it in
mM. Nothing checks the magnitude.
**Do instead:** multiply by 1000 at the boundary, and convert ms to s there too.
<!-- verified: Land2017, calcium_trace (µM) at SL 2.2: peak 4.80 kPa; the same transient × 1e-3: 0.0019 kPa. With ToR-ORd's own cai left in mM: 0.002 kPa -->

## Almost no tension from a physiological transient: skinned-cell defaults

**What happens:** Land2017 driven by ToR-ORd's calcium peaks at 0.03–0.12 kPa; Lewalle2024 with
`calcium_trace` (peak 1.1 µM) at 0.001 kPa.
**Why:** both models' defaults are calibrations to skinned cells, which need several µM of calcium
(Land2017 `ca50_ref` 2.5 µM; Lewalle2024 half activation at 5.6 µM). An intact cell's calcium
peaks below 1 µM (ToR-ORd: 0.38 µM).
**Do instead:** for Land2017 use an intact-muscle set (Table B's whole-organ values, or the
ToR-ORd-Land values; [models.md](models.md)); for Lewalle2024, calibrate and say so. Check the
peak tension against what the user expects before building on it.
<!-- verified: ToR-ORd endo 1 Hz fifth beat; Land2017 defaults 0.03 / 0.12 kPa at SL 1.8 / 2.2; whole-organ set 2.3 / 144; ToR-ORd-Land set 12.7 / 111. Lewalle2024 steady 1 µM 0.002 kPa, 5 µM 9.0 kPa (SL 2.2) -->

## `Ta_max` does nothing, or the "kPa" are fractions

**What happens:** `Land2017(1, Ta_max=1000.0)` gives the same tension as the default. Rice2008
peaks at 0.40 "kPa".
**Why:** only RDQ18, Rice2008 and Tran2010 use `Ta_max`; the others compute tension from their own
parameters (`Tref`, `a_XB`, `kstiff1`/`kstiff2`, `K_myo`/`rho_myo`). Rice2008 and Tran2010 return the
paper's normalized force × `Ta_max`, default 1.0.
**Do instead:** scale the model's own parameter, or pass `Ta_max` in kPa to RDQ18, Rice2008,
Tran2010 ([models.md](models.md)).
<!-- verified: Land2017 with Ta_max=1000 at 2 µM, 0.5 s: 39.1 kPa, as with the default; Rice2008 twitch peak 0.404 with the default, 83 at 2 µM with Ta_max=100 -->

## A misspelled parameter is ignored

**What happens:** `Land2017(1, params={"Tref_typo": 1.0})` runs with the default `Tref` and no
warning.
**Why:** the models update their parameter dictionary with whatever keys they get.
**Do instead:** copy keys from `default_parameters()`, and check after construction:
`set(params) <= set(Land2017.default_parameters())`.
<!-- verified: Land2017(1, params={"Tref_typo": 1.0}) constructs without error -->

## The coupled stretch oscillates: segregated coupling without `Ka`

**What happens:** in a staggered EP–contraction–mechanics loop the stretch flips sign from step to
step, goes non-physical, and gets worse as `dt` shrinks.
**Why:** with the tension held as a dead load the scheme is unstable whenever the active stiffness
exceeds the passive one (Regazzoni & Quarteroni 2020).
**Do instead:** add `Ka × (λ_new - λ_old)` to the active tension in the mechanics solve
([coupling.md](coupling.md)), or let simcardemsx's backend do it.
<!-- verified: unloaded 0D fibre, E = 20 kPa, Land2017 ToR-ORd-Land set on ToR-ORd's calcium, 500 ms: without Ka, 428 / 1604 / 4604 direction flips and min λ -3.0 / -0.7 / -9.0 at dt 1 / 0.25 / 0.1 ms; with Ka, one flip, min λ 0.786, error 7.3e-3 / 1.8e-3 / 4.6e-4 -->

## Calcium buffered twice, or not at all

**What happens:** a two-way coupled model gives a calcium transient that is too small and slow
(twice) or too large and fast (never), with no error.
**Why:** troponin binds calcium. A cell model with its own troponin buffer plus a contraction model
whose binding flux is fed back counts it twice; a cell model with troponin removed and no flux
fed back counts it never.
**Do instead:** one way: leave the cell model alone and do not feed anything back. Two way:
remove the cell model's troponin buffer and add `J_TRPN = get_calcium_binding_rate() * trpnmax / 1000`
(mM/ms) to its calcium equation ([coupling.md](coupling.md)).
<!-- verified: not run; from docs/models/index.md ("Calcium buffering") and simcardemsx.units.troponin_flux; the rate's unit (per s) checked in base.py -->

## RDQ18 is slow and has no force–velocity response

**What happens:** a mesh simulation with RDQ18 crawls; a shortening muscle loses no force.
**Why:** RDQ18 has 2176 states per cell and an explicit 25 µs sub-step; its `Ka` is identically
zero (no strain-rate feedback).
**Do instead:** Land2017 or Lewalle2024 for meshes and for anything with shortening; RDQ18 for
its own physics (cooperativity along the filament) on few cells.
<!-- verified: 1000 cells, one 1 ms step: RDQ18 1.79 s, Land2017 0.68 ms; RDQ18 get_active_stiffness() is 0 throughout a twitch -->

## The installed version looks wrong

**What happens:** `crossbridge.__version__` reports an old release, or a model the docs list is
missing from `MODEL_REGISTRY`.
**Why:** the version comes from the installed metadata, not the code: a checkout on `PYTHONPATH`
reports the installed release's version. Separately, a dependent package can have pulled in an
old crossbridge.
**Do instead:** check by feature (`sorted(crossbridge.MODEL_REGISTRY)`), and upgrade after asking
if a model is missing ([install.md](install.md)).
<!-- verified: with crossbridge 0.3.4 installed and src/ of 0.6.0 on PYTHONPATH, __version__ printed 0.3.4 while MODEL_REGISTRY had nine models; 0.3.4 alone has four -->

## NaN calcium, NaN tension

**What happens:** a NaN in the calcium array (a cell model that blew up, an interpolation off the
end) becomes a NaN tension with no error.
**Why:** inputs are not checked.
**Do instead:** check the inputs and outputs with `numpy.isfinite` in a coupled loop, and stop at
the first non-finite value.
<!-- verified: Land2017 advance_step(1e-3, nan, 2.2) gives Ta = nan without a warning -->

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
**Do instead:** generate with `rush_larsen_2` (0.46 % at 1 ms) or use a smaller step.
<!-- verified: Land2017, calcium_trace, SL 2.2, 0.6 s: generalized_rush_larsen 12.5 % / 1.2 % at 1 / 0.1 ms; rush_larsen_2 0.46 % / 0.04 %; coupled form (inputs as missing variables) with rush_larsen_2 peak 4.800 vs class 4.803 -->

## A figure script runs and produces nothing

**What happens:** `python demo/reproduce_figures_land2017.py` finishes without a figure on a
machine without a display.
**Why:** most figure scripts save only with `--save` and otherwise call `plt.show()`.
**Do instead:** pass `--save` (or read the script's `__main__` block: one saves unless given
`--show`); the PNGs land in the current folder.
<!-- verified: reproduce_figures_land2017.py with MPLBACKEND=Agg and no flag wrote nothing (4 s); compare_models.py likewise (62 s); --save flags checked in each demo's __main__ -->
