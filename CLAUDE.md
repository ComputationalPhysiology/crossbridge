# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

- `crossbridge`: vectorized Python library of reduced-order cardiac myofilament activation models (RDQ18, RDQ20-MF, Land2017, Lewalle2024, Tewari2016, Marzban2020, Musgrave2025, Rice2008, Tran2010), all sharing one interface so they're swappable.
- Published on PyPI as `crossbridge`.
- Model background/references live in `docs/models/`, not README.md (kept short by design).

## Commands

- Install (editable, dev): `pip install -e ".[test]"`
- Run all tests: `pytest`
- Run one test: `pytest tests/test_rdq18.py::test_probability_conservation`
- Lint/format/typecheck (matches CI's `pre-commit.yml`): `pre-commit run --all-files` (or individually `ruff check .`, `ruff format .`, `mypy --config-file pyproject.toml`)
- Demos need `pip install ".[demos]"`; run directly, e.g. `python demo/compare_models.py`. `demo/fem.py` additionally needs `dolfinx`/`pulse`, not covered by any extra.

## Architecture

- All models subclass `CardiacActivationModel` (`src/crossbridge/base.py`):
  `ModelClass(num_cells, Ta_max, params=None)`, `.default_parameters()`,
  `.advance_step(dt, Ca_val, SL_vals, dSL_vals=None)`, `.get_active_tension()`,
  `.get_active_stiffness()`, `.bound_calcium_fraction()`, `.reset()`. All are `@abstractmethod` —
  a subclass missing one fails loudly at instantiation rather than silently returning something
  wrong. `get_calcium_binding_rate()` is concrete on the base and needs no per-model work, but
  each model's stepping entry point **must** call `self._begin_step(dt)` before mutating state,
  and its `reset()` must clear `_last_dt`. Each `__init__` builds `self.p` with
  `self._parameters(params)` (raises `ValueError` on a key not in `default_parameters()`), and
  each stepping entry point calls `self._check_inputs(Ca_val, SL_vals, dSL_vals)` before
  `_begin_step` (raises on a non-finite input, state untouched); `tests/test_inputs.py` runs both
  over the registry. `Land2017.whole_organ_parameters()` (Table B) and `torord_land_parameters()`
  (Margara et al. 2021) are its intact-muscle sets.
- **Adding a new model** — do all of: implement the class in `src/crossbridge/<name>.py`; register
  it in `MODEL_REGISTRY` and `__all__` in `src/crossbridge/__init__.py`; add `docs/models/<name>.md`
  and list it in `_toc.yml`; add an `automodule` block to `docs/api.rst`; write
  `src/crossbridge/<name>.ode` to the contract, set `ODE_FILE`, and pin it with an equivalence test
  in `tests/test_ode_files.py` (adding the class to `WITH_ODE` and `OUTPUTS` there runs the contract
  tests on it). A model that cannot be written as an `.ode` keeps `ODE_FILE = None`, says why on its
  docs page, and joins RDQ18 in `tests/test_ode_file_attribute.py`. The registry-parametrized
  tests in `tests/test_active_stiffness.py` pick the model up automatically.
- `get_active_stiffness()` returns `Ka = d(dTa/dt)/d(dLambda/dt)` in the same units as
  `get_active_tension()` (kPa), per unit dimensionless `Lambda = SL/SL0`. It is what lets a caller
  couple a model to a mechanics solver without the oscillatory instability of a naive staggered
  scheme (Regazzoni & Quarteroni 2020) — see `docs/models/index.md`. Formulas are per-family:
  distortion-decay models (`Land2017`, `Lewalle2024`) use `h*Tref/rs*(As*S + Aw*W)`; `RDQ20MF` uses
  `a_XB*frac_SO*(mu0_P + mu0_N)`; the strain-moment models (`Tewari2016`, `Marzban2020`) use
  `SL0*OV_thick*kstiff1*(p2_0 + p3_0)`; `Musgrave2025` (mean-strain states) uses
  `SL0*rho_myo*K_myo*phi_v*(B + C)`; `Rice2008` uses
  `Ta_max*SL0*SOVFthick*(XBprer + XBpostr)/(2*x_0*XBpostr_max)` (its overlap's own dependence on SL
  is not part of `Ka`); `RDQ18` is identically zero (no strain-rate feedback).
  **Never hand-check a new `Ka` by eye** — `tests/test_active_stiffness.py` verifies it by finite
  difference against the model's own dynamics, which is the only thing that keeps it honest when
  the ODEs change later.
- **Metabolites during a run**: `set_metabolites(**values)` on the base sets any of a model's
  `METABOLITES` (Tewari2016, Marzban2020, Musgrave2025: MgATP, MgADP, Pi; Tran2010 also pH) from the
  next step, state untouched, a number or one value per cell, and calls the model's
  `_metabolites_changed()` to derive its rate constants again (each `__init__` calls it too). With
  one value per cell those constants (`_per_cell_constants`) become arrays; a path that steps some
  cells alone (Musgrave2025's clamp split, Rice2008's per-cell strain sub-steps) wraps itself in
  `with self._cells(i):`, which narrows them to those cells. A new such path must do the same, or a
  per-cell array meets a subset of cells and fails to broadcast. `tests/test_metabolites.py`.
- `bound_calcium_fraction()` / `get_calcium_binding_rate()` exist so a coupled EP model can get its
  troponin buffering flux back (`J_TRPN = rate * trpnmax`); without it calcium is either buffered
  twice or not at all, with nothing raised. The rate is the **mean over the last step**, not an
  instantaneous derivative, so that a segregated coupling conserves calcium exactly —
  `tests/test_calcium_binding.py::test_reported_flux_conserves_calcium` asserts that identity to
  1e-10 and is the test to keep working if you touch this.
- Model `dt` differs by ~40x across the registry (1e-3 s for the Land family, 2.5e-5 s for the
  RU-tensor models, whose RU integrator is explicit). `advance_step` takes a step of any length:
  RDQ18 (`advance_ODE`) and RDQ20MF split it into sub-steps of at most `model.dt`, with calcium and
  length held over the step, and the Land family sub-steps at its own `_TARGET_SUBSTEP`. Until
  RDQ20MF did, a longer call took one Euler step of that length and advanced the crossbridges on
  every 40th call whatever its length, so a coupled solver stepping at 1 ms got no tension for
  40 ms; the long-step tests in `tests/test_rdq20mf.py` pin the fix. `Tewari2016` and `Marzban2020`
  sub-step at their own `_TARGET_SUBSTEP` (0.1 / 0.2 ms), each sub-step an exact matrix exponential
  of their linear system with the nonlinear terms frozen (Tewari2016) or linearized (Marzban2020,
  whose thin filament relaxes in ~0.1 ms) about a predicted midpoint; both are second order.
  `Musgrave2025` does the same at 0.1 ms with its rates frozen, and splits a sub-step in which its
  free heads `A = max(0, Z - N - B - C)` come off the clamp at zero (without the split, a 0.2 ms
  sub-step was first order there, 2e-4 from its `.ode`). `Rice2008` sub-steps at 0.1 ms
  (`_TARGET_SUBSTEP`, rates frozen at a predicted midpoint, second order) and more while the length
  moves fast: at most `_STRAIN_PER_SUBSTEP` = 0.35 `x_0` of strain per sub-step, capped at
  `_MAX_STRAIN_SUBSTEPS` (500) per call, each cell finishing at its own count so that its result
  does not depend on its batch. Each sub-step exponentiates its system block by block, exact
  because with the rates frozen the blocks share no entry: troponin, `N_NoXB`/`P_NoXB` and the 2x2
  strains in closed form (Putzer), the 3x3 occupancies with `expm_batch` about their Markov chain
  tree steady state (never singular, so no `solve_batch`, which would raise for the whole batch on
  one NaN cell). `_blocks` is the one definition; `_system` assembles it into the dense matrix the
  `.ode` derivative test pins, and `test_substep_is_the_exponential_midpoint_of_its_system` pins
  the step to that matrix's exponential in 50-digit mpmath. At 31920 cells a 1 ms call takes
  ~0.10 s with numba and ~0.66 s without, against ~2.8 s for the one dense 10x10 exponential it
  replaced, whose single scaling exponent let the stiff strain coefficients overscale the slow
  blocks. `_EXP_ARG_MAX` (20), the cap on the hfmd/gxbmd exponents, was chosen against that
  overscaling and stays as part of the model and its `.ode`: at 40 the dense step sat 2.6x Ta's
  peak from Radau in a 50 um/s stretch at every sub-step from 1e-4 to 2e-6 s alike, so **judge
  its accuracy against Radau of its `.ode`, not by self-convergence**.
  With 20 it converges to the model at every velocity measured (sustained lengthening at 1 ms
  calls within 1.5e-3 of the peak at 5-300 um/s; `tests/test_rice2008.py` pins the worst cases).
  RDQ20MF refreshes its Ca-dependent rates every `freq_rates_update` (10) sub-steps and
  advances its crossbridges at every sub-step, exactly for the RU state held (closed form,
  `_XB_advance`). It used to advance them every 40th sub-step with the velocity of that one call,
  which missed or multiplied tenfold any length change shorter than 1 ms and made a 1 ms
  staircase; `test_fast_stretch_response_does_not_depend_on_when_it_falls` pins the fix. Tests
  that check a model's own dynamics still step at `model.dt`.
- `src/crossbridge/myofilament.py`: `ActivationModel`, a `runtime_checkable` `Protocol` with the part
  of the interface a caller needs (`num_cells`, `p` and the stepping, reading and state methods;
  `num_cells` and `p` are read-only properties there so that a `dict` attribute satisfies them),
  which every registry class and models written elsewhere satisfy without subclassing; and `Myofilament`, a model behind `ca_scale`, `force_scale` and `rate_scale` with an
  optional `buffer` model reporting the calcium binding rate, which satisfies the protocol itself.
  `tests/test_myofilament.py` pins each factor against the bare model (`rate_scale` is a longer
  step at a slower velocity, to 1e-12). `p["SL0"]` is optional: RDQ18 has none (its `Ka` is
  zero), so `Cells` and `Myofilament` read it only for `strain_reference` / the stretch methods;
  a `runtime_checkable` Protocol checks only that attributes exist, which is why
  `test_every_model_runs_*` drive every registry model through both.
- `src/crossbridge/protocols/`: experiments for any `ActivationModel`. `Cells` (one instance, with
  `health()`), `steady.py` (`force_calcium`, `length_tension`), `length.py` (`drive`,
  `length_segments`, `complex_modulus`, `isovelocity`), `analysis.py` (summaries, `recovery_rate`,
  `fit_force_velocity`). Protocols that need fresh cells take a factory `make(n)`. The Land2017
  figure script uses them for Figs B-D, bit-identical to its hand-written loops.
  `length_segments` sets step i of a segment to `start + (end - start) * (i + 1) / n`, so a ramp
  ends exactly on its length. `tests/test_protocols.py`.
- Each model file (`rdq18.py`, `rdq20mf.py`, `land17.py`, `lewalle2024.py`, `tewari2016.py`,
  `marzban2020.py`, `musgrave2025.py`, `rice2008.py`, `tran2010.py`) is self-contained (Tran2010
  subclasses Rice2008 and reuses its integrator) and
  fully vectorized — NumPy arrays with a `num_cells` dimension, no per-cell Python loop.
  `advance_step` is the portable cross-model entry point; some models also keep an original,
  more detailed entry point (e.g. `RDQ18.advance_ODE`).
- `src/crossbridge/_linalg.py`: batched `solve_batch` + `expm_batch` for the small dense systems of
  `Land2017` (3x3) and `Lewalle2024` (5x5), which solve for a steady state and exponentiate one
  matrix per cell per sub-step (`Rice2008` uses `expm_batch` alone, for its 3x3 occupancies) — at
  organ scale (~32k cells/rank) those two lines were essentially all of `advance_step`. `expm_batch` exists rather than calling `scipy.linalg.expm` on the stack
  because each matrix must keep **its own** scaling-and-squaring exponent: cell norms span decades
  (`CaTRPN ** (-nTm / 2)`), so one shared exponent loses the cells far from the dominant norm, and
  scipy's stacked mode is a Python loop internally anyway. `solve_batch` is just LAPACK's algorithm
  (Gaussian elimination with partial pivoting) without the per-matrix dispatch, and raises
  `LinAlgError` on an exact singularity as numpy does. Two implementations of each — unrolled numba
  kernels (70x / 25x for the exponential, 12x / 7.5x for the solve; the unrolling is what buys it,
  an `@njit` kernel using `@` on 3x3 arrays allocates per cell and is no faster than scipy) and
  numpy fallbacks used when numba is absent, as it is in CI (numba is the optional `fast` extra,
  kept out of `test` so the suite still installs on Python versions numba lags behind). Together
  they take `advance_step` at 31920 cells from ~1.8 s to ~47 ms (Land2017) and ~2.7 s to ~165 ms
  (Lewalle2024). **The unrolled kernels are written by `tools/generate_linalg.py` — change the
  algorithm there and re-run it rather than editing them by hand**; the emitter is the reviewable
  form of code nobody can check by eye, and `test_module_matches_its_generator` fails if the two
  ever diverge. `tests/test_linalg.py` also pins the
  invariant that makes batching legitimate: a matrix alone and the same matrix inside a mixed-norm
  batch of thousands come back bit-identical.
- **`.ode` files.** `src/crossbridge/land2017.ode`, `lewalle2024.ode`, `rdq20mf.ode`, `tewari2016.ode`,
  `marzban2020.ode`, `musgrave2025.ode`, `rice2008.ode` and `tran2010.ode` (package data, `*.ode`) are the models as gotranx files, so gotranx can generate them for other targets
  (C, Julia, UFL) and a caller can supply their inputs from another model. Each class points at
  its file through `ODE_FILE` (`ClassVar[Path | None]` on `CardiacActivationModel`: `None` there and
  on `RDQ18`). RDQ18 has none on purpose: its 2176 states are 64 families over 34 neighbouring
  triplets, which gotranx cannot write compactly without array states. A file holds the model's
  equations, not the class's integrator. The contract every file follows (`docs/models/index.md`,
  "The models as `.ode` files"): crossbridge's units (s, µM, µm; outputs in kPa); a component
  `inputs` holding the parameters `Ca` [µM], `SL` [µm] and `dSL` [µm/s], so
  `ode - ode.get_component("inputs")` leaves exactly those three missing; the intermediates `Ta`,
  `Ka` (per unit Λ) and `bound_ca`, plus `Tp` for all but RDQ20MF; every other parameter
  named and defaulted as in `default_parameters()`, minus the non-ODE keys `dt`, `Ca0`, `dt_RU`;
  initial states those of `reset()`, a computed one written as a number with its formula in a
  comment; `Min`/`Max` where the class uses `np.minimum`/`np.maximum`. Lewalle2024's string
  switches are numbers: `which_dep` 0 `"totalforce"` (default), 1 `"force"`, 2 `"passiveforce"`,
  3 `"Lambda"`; `dep_k1` 1 `"k1"` (default), 0 `"k2"`.
- **gotranx (2.5) silently rewrites what it takes for a removable singularity**: `load_ode` defaults
  to `remove_singularities=True`, which judges a pole numerically at the file's initial values and
  replaces a window of up to 0.1 around it with the limit. `musgrave2025.ode`'s `B_xB / B` (both
  zero at rest) became `xB = 0` for `|B| < 0.1`, i.e. most of the time, with no error; dividing by
  `Max(B, 1e-12)` avoids it. `test_singularity_removal_changes_nothing` asserts every file generates
  the same code with and without the removal -- keep a division by a state from looking like one.
- `tests/test_ode_files.py` pins each file to its class. Contract tests run over `WITH_ODE` (inputs
  removable, outputs are intermediates, parameters equal to `default_parameters()` both ways,
  initial states equal to `reset()`'s). Land2017 and Lewalle2024 are compared by trajectory
  (`_trajectory_errors`: the class at 1 ms steps against `solve_ivp`, Radau at rtol 1e-11, on the
  generated rhs with the same held inputs, started from the class's own state; each output's max
  error over its peak, < 1e-4). Besides the default parameters, each is run off its defaults
  (`LAND_OFF_DEFAULTS`; `LEWALLE_OFF_DEFAULTS`, with k1 and with k2 feedback), so that a swapped
  or hard-coded parameter shows, and Land2017 has a quick release that asserts it reaches
  `Zs < -1`. A file's computed initial CaTRPN is for the default parameters, so a case off them
  must start from the class's state.
  RDQ20MF is compared by trajectory over `RDQ20MF_PROTOCOLS` (bounds 3e-4 for `Ta`/`Ka`, 1e-3 for
  `bound_ca`: its explicit-Euler RU step, measured 1.2–1.8e-4 and 5.3e-4) and by its derivatives at 50 states (rtol 1e-12), random apart from
  pinned `SL` on every piece of `frac_SO` (asserted) and cells all in `x_0000` and in `x_1111`
  (the mean-field denominators' fallbacks). The looser bounds (Land2017's zero-calcium `Ka`, 3e-3; six Lewalle2024
  force-feedback cases in `LEWALLE_BOUNDS`, 3e-4 to 9e-4, with the class at ten calls per 1 ms)
  are the **class's** integrator error, bounded from measurement after showing that
  the file is not the cause: the reference agrees across Radau, LSODA and BDF, and the class's
  error shrinks with its own step. Treat a new mismatch as a transcription error until it is shown
  the same way.
  The Lewalle2024 cases take ~105 s of the suite's ~390 s (without numba), the Tewari2016 and Marzban2020 ones ~80 s,
  Musgrave2025's ~45 s, Rice2008's ~28 s, and `tests/test_rice2008.py` ~35 s more (~21 s of it the paper tests). The moment models are compared by trajectory over `MOMENT_PROTOCOLS` and off
  their defaults (bound 1e-4, no exceptions; Musgrave2025 also with `diabetic_parameters()` and
  through its clamp), and by derivatives at random states that reach the branches no trajectory
  does (the `f(sigma)` floor, zero overlap, the clamp, the CaTn floor); for them the class's linear
  system at a state *is* the right-hand side. Rice2008 is the same over `RICE_PROTOCOLS`
  (`MOMENT_PROTOCOLS`, the 50 um/s `stretch_at_peak` included, plus a slow stretch), off its
  defaults (`RICE_OFF_DEFAULTS`) and with `rabbit_parameters()`, with bounded exceptions in
  `RICE_BOUNDS` (`release_at_peak` 2.8e-3 and 3.7e-3 with rabbit parameters, the slow stretch
  3.4e-4: the class's integrator, falling with its own sub-step, while Radau, BDF and LSODA agree
  to 2e-10). Its `FLOOR` is in units of `Ta_max` (normalized force), so its Ta below 1 and its Tp
  are held to an absolute 1e-4. `test_rice2008_states_match_its_ode` compares all nine states
  (`N_NoXB`, `P_NoXB` feed no output, so the outputs alone would not), and
  `test_rice2008_derivatives_match_its_ode` the right-hand sides at random states that reach each
  branch, both exponent caps (past `_EXP_ARG_MAX`) and a negative calcium, at `Ta_max` 1 and 50.
- **`rdq20mf.ode` is written by `tools/generate_rdq20mf_ode.py`** — change the generator and
  re-run it (`python3 tools/generate_rdq20mf_ode.py`), never edit the file;
  `tests/test_rdq20mf_ode_generator.py` fails if the two differ. States: `x_{a}{b}{c}{B}` is
  `x_RU[a, b, c, B]`; `mu0_P, mu1_P, mu0_N, mu1_N` are `x_XB[0, 0], [1, 0], [0, 1], [1, 1]`.
  `RDQ20MF._XB_system(dSL_dt) -> (A, b)` is the crossbridge system that `_XB_advance`
  exponentiates, split out so the derivative test can read it.
- gotranx is not a runtime dependency. It is in the `test` extra and the `demos` extra (the demos
  generate ToR-ORd with it), as `gotranx>=2.4.0` in both, the first release with `Min`/`Max`,
  which `land2017.ode` and `lewalle2024.ode` need. Every test that needs it `importorskip`s it, so
  the suite passes without it, with those tests skipped; `tests/test_ode_file_attribute.py` and
  the generator test need no gotranx.
- `Ta_max` semantics differ by model: `RDQ18`, `Rice2008` and `Tran2010` use it directly
  (`Ta_max * compute_permissivity()`; `Rice2008`'s `Ta`, `Ka` and `Tp` are the paper's normalized
  force, ~1 at full activation at 37 °C, times `Ta_max`, default **1.0**, not kPa); the others compute tension
  intrinsically from their own params (`a_XB`/`Tref`/`kstiff1`,`kstiff2`) and only accept `Ta_max` for interface
  compatibility — check which applies before relying on it (`Musgrave2025`: `K_myo`, `rho_myo`).
- `Land2017` is the un-amended base model; `Lewalle2024` extends it by replacing its ad hoc
  `beta0`/`beta1` length-dependent activation with explicit myosin OFF-state feedback.
- `Tewari2016` (rat; strain-moment crossbridges, metabolites, temperature, Rice activation) and
  `Marzban2020` (its extension: Campbell 2018's cooperative thin filament and force-recruited myosin
  OFF state) are reconstructions: the 2016 code was never published, and Table B.1 only reproduces
  the paper's Table E.1 with *all* its rates read at 17 °C (`T_ref_act`), not the `(T - 37.5)/10` the
  paper prints. Marzban2020 follows the curated MATLAB code where it disagrees with the paper's
  Table 7 (`K_coop`, `k_off`), and defaults Pi to 1.0 mM, at which it reproduces the paper's Fig. 3.
  Each module docstring lists what reproduces and what does not; keep those claims in step with
  `tests/test_tewari2016.py` and `tests/test_marzban2020.py`, which pin them. Their large length
  steps (e.g. a 20% slack) break the second-order moment closure itself (it grows without bound
  past ~440 um/s), so protocols like Ktr detach crossbridges via `get_state`/`set_state` instead.
- `Musgrave2025` (human atrial, Musgrave et al. 2025 J Physiol): Razumova's three-state
  stiffness-distortion crossbridges with ATP/Pi-dependent rates and a thermodynamic `k-3`, under
  Land2017's thin filament; `default_parameters()` is the non-diabetic model and
  `diabetic_parameters()` the diabetic one, both the authors' code's values (github.com/
  JuliaMusgrave/AtrialModel_2025_Human, Apache-2.0). Its mean strains are carried as first
  moments `B_xB`, `C_xC` (`xB`, `xC` are properties), so `reset()` can start from no attached
  bridges, which the paper's form (dividing by B and C) cannot. Docstring claims (Fig. 5 twitches,
  Table 2 via `km0 = 0` and Table 3's K, Figs. 8A-10A) are pinned by `tests/test_musgrave2025.py`;
  the demo also reproduces the Fig. 4 complex-modulus misfits (12.5/10.6 kPa) by linearizing the
  `.ode`, and the Fig. 7 work-loop energetics by force-clamping with `get_active_stiffness()`.
- `Rice2008` (rat, Rice et al. 2008 Biophys J; the activation Tewari2016 builds on): where the paper and
  its CellML disagree it takes `kn_p = 500`, `kp_n = 50` /s and Eq. 22's sign from the CellML, and
  `SLrest = 1.9` um and `TmpC = 22.5` from the paper, every one also what the authors' own code (Data
  S1) has. `N_NoXB`/`P_NoXB` are kept as states though they feed nothing. Departures from the CellML's
  literal forms (the class docstring has most; `Max(Tropreg, 0)` is in the code only): division-safe strain coefficients, hfmd/gxbmd exponents capped at 20
  (`_EXP_ARG_MAX`, for `expm_batch`'s scaling; it binds only in fast lengthening, changing the outputs
  by ≤ 1.1e-8), `Max(Tropreg, 0)`, an overlap floor and a calcium clamp at
  0. `tools/compare_rice2008_cellml.py` downloads the CellML and checks the `.ode` against it
  (≤ 4.2e-14 at 200 random states, exit status 1 on a mismatch). The paper's mechanics (series
  spring, afterload, unloaded cell) live in `demo/reproduce_figures_rice2008.py`, not the class; the
  demo shows Fig. 5's caption durations contradicted by its own curves, 5B run at 2.2 um not 2.3, and
  Fig. 4 not reproduced by Data S1 either. The model's equations (CellML/`.ode`, solved with Radau)
  reproduce Data S1's sample outputs (twitch 7e-6, F-Ca ramp 2.5e-5), and the class at 1 ms calls is
  2.1e-5 from that solution on the twitch; `tests/test_rice2008.py` pins each docstring claim.
- `Tran2010` (guinea pig, Tran et al. 2010 Biophys J): `Rice2008` with a reversible MgATP/MgADP/Pi/H+
  cycle (metabolites as params in mM, `pH`; refs `*_ref`), a subclass reusing its integrator through
  the hooks `_x_names`, `_TMPC_REF`, `_set_constants` (P is a state, N derived). Follows the Physiome
  CellML `tran_2009` (CC BY 3.0) also where the paper's Appendix differs (detachment to N, the
  duty-fraction denominator, `hbT` in `XBprer_max`, rates at 310 K = 36.85 °C, `TmpC` 25.85,
  `SLrest` 1.85), except [H+]: the CellML's `10^7/10^pH` uM is 10x, and the paper's Fig. 2B shows the
  true `10^(6-pH)` is what the paper used. `tools/compare_tran2010_cellml.py` corrects that and agrees
  to 3e-13. `tests/test_tran2010.py` pins Figs. 2A-D, 3A-B, 5 and the one non-reproducing claim (13%
  MgADP rise: the model gives x2.28); the `release_at_peak` .ode bound is 1.7e-3 (`TRAN_BOUNDS`).
  `demo/reproduce_figures_tran2010.py` plots Figs. 2-5; its steady states set the state directly
  (private `_rates`/`_blocks`, checked against `advance_step`), and its Fig. 4 simulates the class at
  the paper's 0.25% amplitude, which is not in the linear range (12% off the linearized `.ode` at 20 Hz).
- `src/crossbridge/utils.py`: synthetic `calcium_trace()`/`sl_trace()` generators for tests/demos,
  not physiological data; `janssen_calcium(t, frequency)`, Marzban et al.'s fits to measured rat
  calcium transients at 2-10 Hz, which drive the Tewari2016/Marzban2020 demos and tests; and
  `musgrave_calcium(t, diabetic)`, a 30-harmonic Fourier fit to the 1 Hz human atrial transients
  of Musgrave et al.'s code (within 0.4%/1% of amplitude), so that the Apache-2.0 traces themselves
  are not shipped in this MIT package; and `rice_calcium(t, ...)`, Rice et al.'s Eqs. 54-55
  difference-of-exponentials transient with Table 3's defaults, which drives the Rice2008 twitches.
- `new_models/` and `beard-model/` (paper PDFs + reference ports; `beard-model/Rat-Cardiac-Energetic`
  is the curated MATLAB code of Marzban2020), `rice-code/` (the paper's Data S1, the authors' XPP
  code for Rice2008; untracked, **no licence, never commit or copy from it**) and root `main.py` are reference/scratch material,
  not part of the installable package (`tool.setuptools.packages.find` only picks up `src/`) —
  treat `new_models/` as read-only ground truth when checking a port's numerics.

## Agent skill

- `plugins/crossbridge/skills/crossbridge-models/` is an agent skill (Agent Skills format) for
  users of the package, packaged as a Claude Code plugin with this repository as its marketplace
  (`.claude-plugin/marketplace.json`). `plugin.json` has no `version` on purpose: installs follow
  the repository's commits, so a release needs no change to it.
- `tests/test_agent_skill.py` checks that every crossbridge name, keyword argument, method, model
  name, `params` key, gotranx scheme, `.ode` file and repository path the skill uses exists, and
  that every model in `MODEL_REGISTRY` has a row in the skill's `models.md`. When you add or
  rename a model, a parameter, a public function or a demo, update the skill in the same change.
- The skill's numbers (costs, peak tensions, the coupling study) come from runs recorded in
  `<!-- verified: ... -->` comments next to them in the skill's files; rerun them when a model's
  numerics change.

## Documentation

- Per-model background+references: `docs/models/*.md` (+ `index.md` overview). Per-demo
  descriptions: `demo/index.md`.
- Citations: add entries to `docs/refs.bib`, reference via `` {cite}`key` `` (MyST role; works
  both in `.md` files and inside jupytext-formatted demo `.py` files). Bibliography renders via a
  bare `` ```{bibliography}``` `` directive in `docs/models/index.md`.
- Docs are a jupyter-book site (`_config.yml`, `_toc.yml`) — new doc pages must be added to
  `_toc.yml` or they won't appear in the built site.

## Demos

- The demos listed in `_toc.yml` are jupytext notebooks (`# %%` cells) executed by the docs build,
  written to be read: each section's markdown, then its code, then the cell that draws its figure
  (a call such as `plot_fig2()` straight after the `def`), so the figure lands in its section. No
  `if __name__ == "__main__"` block or argparse. Each figure goes through `_save_and_show`, which
  saves the PNG in the current folder and calls `plt.show()` (a no-op with `MPLBACKEND=Agg`).
  `reproduce_figures.py` and `reproduce_figures_rdq20mf.py` are plain scripts outside the docs,
  still with `--save`.
- `holzapfel_torord_isometric.py` / `_isotonic.py`: couple `RDQ18` to a ToRORd EP model and
  `zero_mech` (Holzapfel-Ogden tissue mechanics). Running them generates
  `demo/ToRORd_dynCl_endo.{cellml,ode,py}` (downloaded/code-generated via `gotranx`, not
  hand-written) plus PNG outputs.
- `fem.py`: couples `RDQ18` to a 3D FEM mesh via `dolfinx`/`pulse`.
- `compare_models.py`: drives all models through an identical Ca/SL protocol via `get_model()`
  to verify the shared interface.
