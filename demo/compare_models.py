# %% [markdown]
# # Comparing the models
#
# Side-by-side comparison of every model in `crossbridge.MODEL_REGISTRY`.
#
# All of them subclass `CardiacActivationModel` and share the same construction
# and stepping interface (`ModelClass(num_cells, Ta_max, params)`,
# `advance_step(dt, Ca_val, SL_vals, dSL_vals=None)`, `get_active_tension()`),
# even though their internal state representations, internal time steps, and
# `Ta_max` semantics differ substantially -- see "Choosing a Model" on the
# models page. This notebook drives every model through the *same* calcium
# transient and sarcomere-length protocol, by name through the registry, to
# show that a coupling loop written against the shared interface works
# unchanged when the model is swapped; a model added to the registry joins the
# comparison without any change here.
#
# Two comparisons are made:
#
# 1. Isometric twitch under a shared calcium transient at a common SL,
#    compared both in raw units and peak-normalized (to compare kinetics
#    independent of each model's own tension scale).
# 2. Steady-state length dependence (Frank-Starling), each model held at the
#    calcium level that half-activates it at the reference SL and
#    peak-normalized to its own value there -- every model reproduces
#    length-dependent activation, through different mechanisms (filament
#    overlap, ad hoc calcium-sensitivity shifts, myosin OFF-state feedback).
#
# The models are calibrated to different species, tissues and calcium
# transients, and only RDQ18, Rice2008 and Tran2010 use `Ta_max` as a tension
# scale, so the *raw* magnitudes shown here are not a physical comparison
# between models -- only the normalized panels should be read that way.
#
# This can also be run as a standalone script, saving each figure to a PNG
# file instead of displaying it inline:
# ```bash
# python demo/compare_models.py --save
# ```

# %%
import numpy as np
import matplotlib.pyplot as plt

from crossbridge import MODEL_REGISTRY, get_model, calcium_trace

# %% [markdown]
# ## Model configuration

# %%
MODELS = list(MODEL_REGISTRY)
# A tension scale for the models that take it from `Ta_max` (RDQ18's default
# is 100 kPa; Rice2008's and Tran2010's 1, a normalized force). The others
# compute tension from their own parameters and ignore it.
TA_MAX = 60.0  # [kPa]
COLORS = {name: plt.get_cmap("tab10")(i % 10) for i, name in enumerate(MODELS)}

DT = 1e-3  # [s] one call per ms; each model sub-steps internally
REFERENCE_SL = 2.0  # [um]
SL_SWEEP = np.linspace(1.9, 2.1, 11)  # [um]


def _make(name, num_cells):
    return get_model(name)(num_cells=num_cells, Ta_max=TA_MAX)


def _uses_ta_max(name):
    """Whether doubling `Ta_max` doubles the tension, found by running the model."""
    tension = []
    for Ta_max in (1.0, 2.0):
        model = get_model(name)(num_cells=1, Ta_max=Ta_max)
        for _ in range(50):
            model.advance_step(DT, 2.0, REFERENCE_SL)
        tension.append(model.get_active_tension()[0])
    return not np.isclose(tension[0], tension[1])


def _print_model_table():
    print(f"{'Model':<14} {'Ta_max used?':<14} {'internal dt':<12} {'.ode file':<10}")
    print("-" * 52)
    for name in MODELS:
        ModelClass = get_model(name)
        ode = ModelClass.ODE_FILE.name if ModelClass.ODE_FILE else "-"
        used = "yes" if _uses_ta_max(name) else "no"
        print(f"{name:<14} {used:<14} {ModelClass(num_cells=1).dt:<12.1e} {ode:<10}")


_print_model_table()

# %% [markdown]
# ## Twitch comparison


# %%
def _run_twitch(name, ca_fn, sl, duration):
    model = _make(name, 1)
    t_arr = np.arange(0.0, duration, DT)
    Ca_t = ca_fn(t_arr)

    Ta_hist = np.zeros(t_arr.size)
    for i, ca in enumerate(Ca_t):
        model.advance_step(DT, ca, sl)
        Ta_hist[i] = model.get_active_tension()[0]
    return t_arr + DT, Ta_hist  # Ta_hist[i] is the tension at the end of step i


def plot_twitch_comparison(save=True):
    print("Comparing isometric twitches across models...")

    duration = 1.2  # [s]

    def ca_fn(t):
        return calcium_trace(t, c0=0.1, cmax=3.0, tau1=0.02, tau2=0.13, t0=0.05)

    traces = {name: _run_twitch(name, ca_fn, REFERENCE_SL, duration) for name in MODELS}

    fig, axes = plt.subplots(3, 1, figsize=(7, 10), sharex=True)

    t_ca = np.arange(0.0, duration, DT)
    axes[0].plot(t_ca, ca_fn(t_ca), color="black")
    axes[0].set_ylabel(r"$[Ca^{2+}]_i$ [$\mu$M]")
    axes[0].set_title(f"Shared calcium transient (SL = {REFERENCE_SL:.1f} um)")
    axes[0].grid(True, alpha=0.2)

    ax = axes[1]
    for name, (t_arr, ta) in traces.items():
        ax.plot(t_arr, ta, color=COLORS[name], label=name)
    ax.set_ylabel(r"$T_a$ [kPa]")
    ax.set_title("Raw active tension (not cross-calibrated -- see intro above)")
    ax.legend(fontsize="small", ncol=2)
    ax.grid(True, alpha=0.2)

    ax = axes[2]
    for name, (t_arr, ta) in traces.items():
        peak = ta.max()
        ta_norm = ta / peak if peak > 0 else ta
        ax.plot(t_arr, ta_norm, color=COLORS[name], label=name)
    ax.set_xlabel("t [s]")
    ax.set_ylabel(r"$T_a / T_a^{max}$ [-]")
    ax.set_title("Peak-normalized (kinetics comparison)")
    ax.set_xlim(0, duration)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    fname = "compare_models_twitch.png"
    if save:
        fig.savefig(fname, dpi=200, bbox_inches="tight")
        print(f"  Saved: {fname}")
    else:
        plt.show()
    plt.close(fig)


# %% [markdown]
# ## Length-dependence comparison
#
# Length-dependent activation is most visible on the steep part of a model's
# force-calcium relation, and each model's sits at a different calcium. So
# each model first runs a grid of calcium levels at the reference SL (one cell
# per level, in one instance), interpolates (in log calcium) the level at which
# its tension is half of its largest, then runs the SL sweep at that level.

# %%
CA_GRID = np.logspace(np.log10(0.1), np.log10(30.0), 13)  # [uM]


def _steady_tension(name, Ca, SL, duration=1.0):
    model = _make(name, np.size(Ca * SL))
    for _ in range(int(round(duration / DT))):
        model.advance_step(DT, Ca, SL)
    return model.get_active_tension()


def _run_length_dependence(name, sl_values):
    ref = _steady_tension(name, CA_GRID, np.full(CA_GRID.size, REFERENCE_SL))
    ca = 10.0 ** np.interp(ref.max() / 2, ref, np.log10(CA_GRID))  # tension rises with Ca
    sl_values = np.asarray(sl_values, dtype=float)
    return ca, _steady_tension(name, np.full(sl_values.size, ca), sl_values)


def plot_length_dependence_comparison(save=True):
    print("Comparing length-dependent activation across models...")

    fig, ax = plt.subplots(figsize=(6, 5))
    ref_idx = np.argmin(np.abs(SL_SWEEP - REFERENCE_SL))
    for name in MODELS:
        ca, ta = _run_length_dependence(name, SL_SWEEP)
        ref = ta[ref_idx]
        ta_norm = ta / ref if ref > 0 else ta
        label = f"{name} ({ca:.2g} uM)"
        ax.plot(SL_SWEEP, ta_norm, "o-", color=COLORS[name], label=label, markersize=4)

    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("SL [um]")
    ax.set_ylabel(f"$T_a$ / $T_a$(SL={REFERENCE_SL:.1f} um)  [-]")
    ax.set_title("Length-dependent activation, normalized to a common reference SL")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()

    fname = "compare_models_length_dependence.png"
    if save:
        fig.savefig(fname, dpi=200, bbox_inches="tight")
        print(f"  Saved: {fname}")
    else:
        plt.show()
    plt.close(fig)


# %% [markdown]
# ## Generate the figures
#
# `__name__ == "__main__"` is true both when this file is run directly as a
# script and when it is executed as this notebook, so the same block serves
# both: inline display here, or `--save` to write PNG files when run from
# the command line. `parse_known_args` (rather than `parse_args`) makes this
# robust to being executed under a Jupyter kernel, whose own launcher
# arguments would otherwise be rejected as unrecognized.

# %%
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare every model in crossbridge.")
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save figures to PNG files instead of displaying them interactively.",
    )
    args, _ = parser.parse_known_args()

    plot_twitch_comparison(save=args.save)
    plot_length_dependence_comparison(save=args.save)

    print("\nDone.")
