# Examples & Demos

The `demo/` folder contains several scripts demonstrating how to couple the `crossbridge` model to different physics scales:

## 1. Reproducing the Papers (`reproduce_figures.py`, `reproduce_figures_rdq20mf.py`, `reproduce_figures_land2017.py`, `reproduce_figures_lewalle2024.py`, `reproduce_figures_tewari2016.py`, `reproduce_figures_marzban2020.py`, `reproduce_figures_musgrave2025.py`, `reproduce_figures_rice2008.py`, `reproduce_figures_tran2010.py`)
Run each standalone model to recreate the original validation figures/results from its paper. The scripts that are pages of this documentation (the model comparison and protocols below included) show each figure under the section it belongs to and save it as a PNG file in the current folder; run as a script on a machine without a display (or with `MPLBACKEND=Agg`) they only save, e.g. `MPLBACKEND=Agg python demo/reproduce_figures_land2017.py`. `reproduce_figures.py` and `reproduce_figures_rdq20mf.py` show their figures with `plt.show()`, or with `--save` write them as PNG files instead.
* **RDQ18 / RDQ20MF — Steady State:** Computes force-calcium relationships, length-dependent activation, and Hill curves.
* **RDQ18 / RDQ20MF — Dynamic Twitches:** Simulates twitches under varying calcium transients and fixed sarcomere lengths.
* **RDQ18 — Tension Redevelopment ($k_{tr}$):** Simulates sudden crossbridge detachment and subsequent exponential recovery.
* **Land2017:** Passive viscoelastic step response, the steady-state force-calcium relationship at three sarcomere lengths (its ad hoc `beta0`/`beta1` length-dependent activation), the biphasic quick-stretch response driven by the distortion-decay crossbridge model, and isometric twitches at different SL using the paper's "whole organ model" recalibration (see the script's docstring for what is/isn't a literal figure reproduction, since the paper's own whole-organ finite-element figure is out of scope for this package).
* **Tewari2016:** Twitches driven by the Janssen et al. (2002) calcium transients at 2-10 Hz and 1.9-2.2 um (the paper's Figs. 2, 3 and F.1, against its model and data), the steady-state force-calcium relation at five sarcomere lengths (Fig. E.1, Table E.1), metabolite and calcium effects on force development (Fig. G.1), tension redevelopment after a slack-restretch (Figs. 4 and H.1), and the reading of the paper's reference temperature this implementation depends on. The script's docstring lists what does and does not reproduce; the paper's heart and circulation figures are out of scope.
* **Marzban2020:** The paper's fit to the Janssen et al. data (its Fig. 3) and the steady-state pCa50 of its caption, force-dependent recruitment from the myosin OFF state and its share in length-dependent activation, twitches and crossbridge ATP turnover at the metabolite levels of sham and failing rat hearts, and a side-by-side comparison with Tewari2016.
* **Musgrave2025:** The human atrial models against their data: the passive model (Fig. 2), and the crossbridge models against the active complex modulus and steady-state stress under five levels of ATP and Pi (Fig. 4, Table 2), linearized from the model's `.ode` file. Then the muscle models driven by the paper's calcium transients (Fig. 3): isometric twitches per muscle and per myofilament area (Fig. 5), work loops at ten afterloads with their work, shortening, velocity, power, crossbridge energy and efficiency (Figs. 6 and 7), and twitches at high Pi, at low ATP and with calcium handling and crossbridges crossed over between the groups (Figs. 8A, 9A and 10A). The script's docstring lists the two places where it differs from the paper.
* **Rice2008:** The paper's steady states and mechanics: the single-overlap fractions and passive force (Fig. 1B-C), force-calcium relations isosarcometric, at fixed muscle length with a series spring and for an unloaded cell (Fig. 3), quick releases and force-velocity relations (Fig. 4), isosarcometric twitches at six lengths and calcium levels (Fig. 5), twitches of an unloaded cell and against series springs (Figs. 6 and 7), and tension redevelopment against calcium and temperature (Fig. 8), the mechanics from a muscle model coupled to the class. The script's docstring lists what reproduces, and what does not: Fig. 4, which the authors' own code does not reproduce either, and the durations printed in Fig. 5's caption, which its own curves contradict.
* **Tran2010:** The paper's metabolite and pH results: force against Pi, Ca50 and maximal force against pH and force-calcium curves at four pH (Fig. 2), force against MgATP at three MgADP levels and tension redevelopment after detaching the strongly bound crossbridges (Fig. 3), complex stiffness against frequency at three Pi levels, simulated at the paper's 0.25% amplitude where the response is not linear (Fig. 4), and maximal force through 15 min of ischemia with its sensitivity to each metabolite, pH and calcium (Fig. 5). The script's docstring lists what reproduces and what does not: Fig. 2C's ends, Fig. 2D's absolute forces, Fig. 4's phase peaks, and the text's 13% MgADP effect.
* **Lewalle2024:** Steady-state force-pCa curves at two sarcomere lengths, the length dependence of active tension (Frank-Starling), and isometric twitches at different SL — showing that myosin OFF-state feedback on total force alone reproduces length-dependent activation (see the script's docstring for what is/isn't a literal figure reproduction, since some of the paper's figures compare against an unimplemented baseline model).

## 2. Model Comparison (`compare_models.py`)
Drives every model in `MODEL_REGISTRY` through the same calcium transient
and sarcomere-length protocol via the `get_model()` registry, to demonstrate that a coupling loop
written against the shared `advance_step`/`get_active_tension` interface works unchanged when the
model class is swapped. Compares twitch kinetics (raw and peak-normalized) and length-dependent
activation (each model at its half-activating calcium, normalized to a common reference SL).

## 3. Experimental Protocols (`protocols.py`)
Applies every protocol of `crossbridge.protocols` to Land2017, Rice2008 (rabbit), RDQ20MF and
Marzban2020, each read with its reader: force-calcium at two lengths (`force_calcium`), steady
length-tension (`length_tension`), twitches at three lengths under one calcium transient (`Cells`,
`drive`, `twitch_metrics`), tension redevelopment after release-restretch (`length_segments`,
`recovery_rate`), the complex modulus (`complex_modulus`) and isovelocity force-velocity with a
fitted hyperbola (`isovelocity`, `fit_force_velocity`). It ends with `Myofilament`, which puts a
model behind calibration factors without changing the protocols. The Land2017 figure script uses
the same functions for its Figs B-D.

## 4. Coupled 0D Electromechanics (`holzapfel_torord_*.py`)
These demos couple the `RDQ18` model to a cell-level electrophysiology model (ToRORd) and a macro-scale tissue mechanics model (`zero_mech` with Holzapfel-Ogden materials).
* **`holzapfel_torord_isometric.py`**: Simulates an isometric contraction where the macroscopic tissue length is clamped ($\lambda=1.0$) and the resulting internal fiber stress is measured over time.
* **`holzapfel_torord_isotonic.py`**: Simulates a fully unloaded free contraction where the active tension forces the tissue to shorten ($\lambda < 1.0$) against zero external stress.

## 5. Finite Element Coupling (`fem.py`)
Demonstrates how to couple the point-wise `RDQ18` model to a full 3D Finite Element Method (FEM) mesh using `dolfinx` and `pulse`. It evaluates the sarcomere model over the integration points of a unit cube.

## 6. Interactive Plotting (`interactive_plot.py`)
An interactive `matplotlib` script that runs a single cell simulation in real-time, displaying the transient states, calcium inputs, and fraction of permissive states visually. This produce a similar plot as the one provided in the Matlab code of the original paper.
