# The models as gotranx `.ode` files

Every model except RDQ18 ships as a [gotranx](https://finsberg.github.io/gotranx) `.ode` file in
the package (`land2017.ode`, `lewalle2024.ode`, `rice2008.ode`, `tran2010.ode`,
`tewari2016.ode`, `marzban2020.ode`, `musgrave2025.ode`, `rdq20mf.ode`). Each class points at its
file through `ODE_FILE` (`None` for RDQ18, whose 2176 states gotranx cannot write compactly).

Use a file when the model has to run outside NumPy: C, Julia or another of gotranx's targets, UFL
inside a finite element form (a monolithic coupling), or one ODE system together with a cell
model. Otherwise use the class: it is tested against the file and has its own accurate
sub-stepping. The docs' Models page (https://computationalphysiology.github.io/crossbridge, section "The models as `.ode` files", from
`docs/models/index.md`) has the full contract.

## What a file contains

- **Units** are the classes': s, µM, µm, outputs in kPa (Land2017's and Lewalle2024's `Tref` and
  `a` in Pa; Rice2008's and Tran2010's outputs in units of `Ta_max`; metabolites in mM).
- **Inputs**: a component `inputs` with three parameters, `Ca` [µM], `SL` [µm] and `dSL` [µm/s].
- **Outputs** are intermediates: `Ta`, `Ka`, `bound_ca` (and `Tp` in all but RDQ20MF), the values
  of `get_active_tension()`, `get_active_stiffness()`, `bound_calcium_fraction()` and
  `get_passive_tension()`.
- **Parameters** have the names and defaults of `default_parameters()`, without `dt`, `Ca0` and
  `dt_RU`. Lewalle2024's string parameters are numbers in its file (`which_dep` 0–3, `dep_k1`
  1 or 0; the table in the docs page).
- **Initial states** are `reset()`'s for the default parameters.

## Generating code

```python
import gotranx
from gotranx.schemes import Scheme
from crossbridge import Land2017

ode = gotranx.load_ode(Land2017.ODE_FILE)
code = gotranx.cli.gotran2py.get_code(ode, scheme=[Scheme.rush_larsen_2])  # Ca, SL, dSL are parameters

coupled = ode - ode.get_component("inputs")
code = gotranx.cli.gotran2py.get_code(coupled, scheme=[Scheme.rush_larsen_2])  # Ca, SL, dSL are missing variables
```

In the second form, every generated function takes a `missing_variables` array after
`parameters`, in the order of the module's `missing` dict: `Ca`, `SL`, `dSL`
(`rush_larsen_2(states, t, dt, parameters, missing_variables)`). That is the form for supplying the
inputs from a cell model or a tissue model; gotranx generates it for Python and UFL. For C and
gotranx's other targets, generate the file as it ships, with the inputs as parameters. The
command line does the same: `gotranx ode2py land2017.ode --scheme rush_larsen_2`, with the file
copied out of the package (`python -c "from crossbridge import Land2017; print(Land2017.ODE_FILE)"`
prints where it is).

## Which scheme

The classes step the Land family at 1 ms. Generated code at the same step, against the class
(Land2017, `calcium_trace`, SL 2.2 µm, maximum error over the peak tension):

| Scheme | 1 ms | 0.1 ms |
|---|---|---|
| `generalized_rush_larsen` | 12 % | 1.2 % |
| `rush_larsen_2` | 0.46 % | 0.04 % |
<!-- verified: code generated with gotran2py.get_code from Land2017.ODE_FILE, Ca held per 1 ms, compared with the class at 1 ms over 0.6 s; the coupled form with rush_larsen_2 peaks at 4.800 kPa against the class's 4.803 -->

Use `rush_larsen_2` (`--scheme rush_larsen_2`; gotranx 2.10 or later, earlier releases have only
the first-order schemes), or a smaller step with a first-order scheme, and check the generated code
against the class over the user's protocol before trusting it. The class
itself is about 1e-4 from a tight Radau solution of the file at 1 ms calls (the package's tests).

## Things to watch

- **The initial calcium binding is a number.** A state the class computes from the parameters,
  such as CaTRPN at the diastolic calcium, is written in the file as its value for the default
  parameters, with the formula in a comment. When you change a parameter it depends on (Land2017:
  `ca50_ref`, `ntrpn`; Lewalle2024: `k_trpn_on`, `k_trpn_off`, `pCa50ref`, `ntrpn`), set it
  yourself, for example `init_state_values(CaTRPN=...)`, or start from a class's state
  (`model.get_state()`).
- **Units against a cell model.** The files are in seconds and µM; most cell models are in ms
  and mM. Joining them in one ODE system needs the conversions written into the equations
  (published electromechanical models such as ToR-ORd-Land carry their own copy of the Land model,
  in ms; those are not crossbridge's files).
- **gotranx's singularity removal** (`load_ode`'s `remove_singularities=True`, the default) leaves
  these files unchanged: the package's tests check every file generates the same code with and
  without it. Keep that true if you edit a file (divide by `Max(x, 1e-12)` rather than by a state
  that is zero at rest).
- **odezoo** lists `land_2017` as a model whose source is this package's `land2017.ode` at a pinned
  commit. Use the installed package's file unless a pinned copy is the point.
