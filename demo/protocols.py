# %% [markdown]
# # Experimental protocols on any model
#
# `crossbridge.protocols` runs the experiments of muscle physiology on any model with the shared
# interface. This demo applies each protocol to four models and reads the results with the
# readers that come with them:
#
# | Section | Protocol | Reader |
# |---|---|---|
# | Force-calcium at two lengths | `force_calcium` | `force_calcium_summary` (in the result) |
# | Length-tension | `length_tension` | |
# | Twitches | `Cells`, `drive` | `twitch_metrics` |
# | Tension redevelopment (ktr) | `length_segments` | `recovery_rate` |
# | Complex modulus | `complex_modulus` | |
# | Force-velocity | `isovelocity` | `fit_force_velocity` |
# | Calibration factors | `Myofilament` around a model | `calcium_at_fraction` |
#
# A protocol that needs fresh cells takes a factory, `make(n) -> model`, and builds a model of as
# many cells as it needs (one per calcium level, length or velocity). One that continues from a
# state takes `Cells`, a model instance that records its health (the lowest tension seen and any
# non-finite value). Calcium is in µM, length in µm, time in s, tension in kPa. Rice2008's tension
# is its normalized force, so the plots divide each model's tension by its own maximum.
#
# ```bash
# python demo/protocols.py --save
# ```

# %%
import numpy as np
import matplotlib.pyplot as plt

from crossbridge import Land2017, Marzban2020, Myofilament, RDQ20MF, Rice2008, calcium_trace
from crossbridge.protocols import (
    Cells,
    calcium_at_fraction,
    complex_modulus,
    drive,
    fit_force_velocity,
    force_calcium,
    isovelocity,
    length_segments,
    length_tension,
    recovery_rate,
    twitch_metrics,
)

MODELS = {
    "Land2017": lambda n: Land2017(n),
    "Rice2008 (rabbit)": lambda n: Rice2008(n, params=Rice2008.rabbit_parameters()),
    "RDQ20MF": lambda n: RDQ20MF(n),
    "Marzban2020": lambda n: Marzban2020(n),
}
# µM, increasing; the last level saturates every model here
CALCIUM = np.logspace(-1.5, 1.5, 40)
CA_MAX = float(CALCIUM[-1])
LENGTHS = [1.9, 2.2]  # µm
SL = 2.2  # µm, the length of the dynamic protocols
HOLD = 3.0  # s to steady state


def _save_or_show(fig, fname, save):
    fig.tight_layout()
    if save:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"  Saved: {fname}")
    else:
        plt.show()
    plt.close(fig)


def _colors():
    return dict(zip(MODELS, plt.rcParams["axes.prop_cycle"].by_key()["color"]))


# %% [markdown]
# ## Force-calcium at two lengths
#
# `force_calcium` puts one cell per (length, calcium) pair in one model instance and holds them
# until steady. Its result carries `force_calcium_summary` per length: Tmax, Ca50 and the Hill
# coefficient read off the curve without a fit. Length-dependent activation shows as a lower Ca50
# at the longer length. The Ca50 at 2.2 µm is the half-activating calcium of the protocols below.


# %%
def run_force_calcium():
    return {name: force_calcium(make, CALCIUM, LENGTHS, hold=HOLD) for name, make in MODELS.items()}


def plot_force_calcium(fca, save=True):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    col = _colors()
    for name, r in fca.items():
        Tmax = r.summary[-1]["Tmax"]
        ax.semilogx(CALCIUM, r.tension[0] / Tmax, "--", color=col[name])
        ax.semilogx(CALCIUM, r.tension[1] / Tmax, "-", color=col[name], label=name)
    ax.set_xlabel("[Ca²⁺] [µM]")
    ax.set_ylabel("T / Tmax at 2.2 µm")
    ax.set_title("Steady force-calcium at 2.2 µm and 1.9 µm (dashed)")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.2)
    _save_or_show(fig, "protocols_force_calcium.png", save)


def ca50(fca, name):
    """Half-activating calcium [µM] of a model at SL."""
    return fca[name].summary[LENGTHS.index(SL)]["Ca50"]


# %% [markdown]
# ## Length-tension
#
# `length_tension` holds one cell per (calcium, length) pair: steady tension against length at
# saturating calcium and at each model's Ca50 of 2.2 µm. Length matters more at partial
# activation.


# %%
SL_RANGE = np.linspace(1.7, 2.4, 15)


def run_length_tension(fca):
    out = {}
    for name, make in MODELS.items():
        T, _ = length_tension(make, SL_RANGE, [ca50(fca, name), CA_MAX], hold=HOLD)
        out[name] = T / fca[name].summary[-1]["Tmax"]
    return out


def plot_length_tension(lt, save=True):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    col = _colors()
    for name, T in lt.items():
        ax.plot(SL_RANGE, T[1], "-", color=col[name], label=name)
        ax.plot(SL_RANGE, T[0], "--", color=col[name])
    ax.set_xlabel("SL [µm]")
    ax.set_ylabel("T / Tmax at 2.2 µm")
    ax.set_title("Steady length-tension at saturating calcium and at Ca50 (dashed)")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.2)
    _save_or_show(fig, "protocols_length_tension.png", save)


# %% [markdown]
# ## Twitches
#
# `drive` steps the cells through prescribed calcium and length, one row per step. Here one cell
# per length gets the same calcium transient (`calcium_trace`). `Cells.hold` first brings them to
# rest at diastolic calcium, a first beat is discarded, and `twitch_metrics` reads developed
# tension, time to peak and relaxation times off the second.


# %%
DT_TWITCH = 1e-3
T_BEAT = np.arange(1, 1001) * DT_TWITCH  # s: one beat sampled after each step
CA_BEAT = calcium_trace(T_BEAT, c0=0.1, cmax=1.5, tau1=0.02, tau2=0.13, t0=0.05)
TWITCH_LENGTHS = [1.9, 2.05, 2.2]


def run_twitches():
    out = {}
    for name, make in MODELS.items():
        cells = Cells.build(make, len(TWITCH_LENGTHS))
        cells.hold(CA_BEAT[0], TWITCH_LENGTHS, HOLD)
        drive(cells, DT_TWITCH, CA_BEAT, TWITCH_LENGTHS)
        T = drive(cells, DT_TWITCH, CA_BEAT, TWITCH_LENGTHS)
        out[name] = (T, [twitch_metrics(T[:, j], DT_TWITCH) for j in range(T.shape[1])])
    return out


def plot_twitches(tw, save=True):
    fig, axes = plt.subplots(1, len(tw) + 1, figsize=(16, 3.8))
    axes[0].plot(T_BEAT * 1e3, CA_BEAT, color="black")
    axes[0].set_ylabel("[Ca²⁺] [µM]")
    axes[0].set_title("calcium")
    for ax, (name, (T, m)) in zip(axes[1:], tw.items()):
        for j, sl in enumerate(TWITCH_LENGTHS):
            ax.plot(T_BEAT * 1e3, T[:, j] / T.max(), label=f"{sl} µm")
        ax.set_title(f"{name}\nRT50 at 2.2 µm: {m[-1]['RT50']:.0f} ms")
    axes[1].set_ylabel("T / its maximum")
    axes[1].legend(fontsize="small")
    for ax in axes:
        ax.set_xlabel("t [ms]")
        ax.grid(True, alpha=0.2)
    _save_or_show(fig, "protocols_twitches.png", save)


# %% [markdown]
# ## Tension redevelopment (ktr)
#
# A release-restretch at saturating calcium through `length_segments`, each segment (duration,
# end length): the cell shortens by 20 % in 1 ms, stays there 20 ms, is stretched to 105 % for
# 4 ms and returns to its length. `recovery_rate` reads ktr = ln 2 / (time from the minimum to
# half recovery) from the redevelopment, plotted here from the return. Land2017's tension does not
# fall near zero on the return but overshoots, dips and recovers slowly (the biphasic response of
# its paper), so its number is the rate of that slow phase rather than a classical ktr.


# %%
KTR_SEGMENTS = [
    (1e-3, 0.8 * SL),
    (20e-3, 0.8 * SL),
    (1e-3, 1.05 * SL),
    (4e-3, 1.05 * SL),
    (1e-3, SL),
    (1.0, SL),
]
T_BACK = sum(d for d, _ in KTR_SEGMENTS[:-1])  # s: the end of the last length change


def run_ktr():
    out = {}
    for name, make in MODELS.items():
        cells = Cells.build(make, 1)
        cells.hold(CA_MAX, SL, HOLD)
        tr = length_segments(cells, CA_MAX, SL, KTR_SEGMENTS, 1e-4)
        after = tr.t >= T_BACK - 1e-9
        ktr, _ = recovery_rate(tr.t[after], tr.tension[after, 0], t0=T_BACK)
        out[name] = (tr.t[after] - T_BACK, tr.tension[after, 0] / tr.tension[-1, 0], ktr)
    return out


def plot_ktr(kt, save=True):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, (t, rel, ktr) in kt.items():
        label = f"{name}: ktr {ktr:.1f} /s" if ktr else f"{name}: no recovery"
        ax.plot(t * 1e3, rel, label=label)
    ax.set_xlim(0, 300)
    ax.set_xlabel("time after the return to 2.2 µm [ms]")
    ax.set_ylabel("T / final tension")
    ax.set_title("Tension redevelopment after release-restretch, saturating calcium")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.2)
    _save_or_show(fig, "protocols_ktr.png", save)


# %% [markdown]
# ## Complex modulus
#
# Sinusoidal length changes of 0.1 % from 0.5 to 50 Hz at half activation: the in-phase (elastic)
# and quadrature (viscous) moduli per unit strain, relative to the isometric tension.
# `complex_modulus` starts each frequency from the state the cells had on entry.


# %%
FREQS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]


def run_complex_modulus(fca):
    out = {}
    for name, make in MODELS.items():
        cells = Cells.build(make, 1)
        T0 = cells.hold(ca50(fca, name), SL, HOLD)[0]
        E1, E2 = complex_modulus(cells, ca50(fca, name), SL, FREQS)
        out[name] = (E1[:, 0] / T0, E2[:, 0] / T0)
    return out


def plot_complex_modulus(cm, save=True):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for name, (E1, E2) in cm.items():
        axes[0].semilogx(FREQS, E1, "o-", label=name)
        axes[1].semilogx(FREQS, E2, "o-", label=name)
    axes[0].set_ylabel("elastic modulus / T0")
    axes[1].set_ylabel("viscous modulus / T0")
    for ax in axes:
        ax.set_xlabel("frequency [Hz]")
        ax.grid(True, alpha=0.2)
    axes[0].legend(fontsize="small")
    fig.suptitle("Complex modulus at half activation, 0.1 % amplitude")
    _save_or_show(fig, "protocols_complex_modulus.png", save)


# %% [markdown]
# ## Force-velocity
#
# `isovelocity` builds one cell per velocity and one isometric cell: each moving cell shortens
# from 1.1 L0 to L0 = 2.0 µm at its own velocity, and its force is read at L0.
# `fit_force_velocity` fits Hill's hyperbola with P0 fixed and reports Vmax, a/P0 and the maximal
# power.


# %%
VELOCITIES = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 4.0])  # [L0/s]


def run_force_velocity():
    out = {}
    for name, make in MODELS.items():
        r = isovelocity(make, CA_MAX, 2.0, VELOCITIES, hold=HOLD)
        out[name] = (r, fit_force_velocity(r["P0"], r["P"], VELOCITIES))
    return out


def plot_force_velocity(fv, save=True):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    col = _colors()
    p = np.linspace(0, 1, 101)
    for name, (r, fit) in fv.items():
        ax.plot(r["P"] / r["P0"], VELOCITIES, "o", color=col[name], label=name)
        if fit["Vmax"] is not None:
            ar = fit["a_P0"]
            b = fit["Vmax"] * ar
            ax.plot(p, b * (1 + ar) / (p + ar) - b, "-", color=col[name], alpha=0.6)
    ax.set_ylim(0, 1.1 * VELOCITIES.max())
    ax.set_xlabel("P / P0")
    ax.set_ylabel("shortening velocity [L0/s]")
    ax.set_title("Isovelocity force-velocity at saturating calcium\n(lines: fitted hyperbolas)")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.2)
    _save_or_show(fig, "protocols_force_velocity.png", save)


# %% [markdown]
# ## A model behind calibration factors
#
# `Myofilament` wraps a model with three factors that need no knowledge of its equations
# (`ca_scale`, `force_scale`, `rate_scale`) and has the same interface, so the protocols take it
# unchanged. The model sees `ca_scale * Ca`, so its Ca50 moves to Ca50 / ca_scale; its tension is
# times `force_scale`. `calcium_at_fraction` reads the calcium of any activation level off a
# curve, here 25 %.


# %%
SCALES = [(0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (1.0, 0.5)]  # (ca_scale, force_scale)


def run_calibration():
    out = {}
    for c, f in SCALES:
        make = lambda n, c=c, f=f: Myofilament(Land2017(n), ca_scale=c, force_scale=f)  # noqa: E731
        out[(c, f)] = force_calcium(make, CALCIUM, SL, hold=HOLD)
    return out


def plot_calibration(cal, save=True):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for (c, f), r in cal.items():
        ca25 = calcium_at_fraction(r.tension[0], CALCIUM, 0.25)
        ax.semilogx(
            CALCIUM,
            r.tension[0],
            label=f"ca_scale {c:g}, force_scale {f:g}: "
            f"Ca50 {r.summary[0]['Ca50']:.2f}, Ca25 {ca25:.2f} µM",
        )
    ax.set_xlabel("[Ca²⁺] [µM]")
    ax.set_ylabel("T [kPa]")
    ax.set_title("Land2017 behind Myofilament")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.2)
    _save_or_show(fig, "protocols_calibration.png", save)


# %%
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Experimental protocols on four models.")
    parser.add_argument(
        "--save", action="store_true", help="Save figures to PNG files instead of showing them."
    )
    args, _ = parser.parse_known_args()

    fca = run_force_calcium()
    print("Force-calcium at 1.9 / 2.2 µm: Tmax [kPa], Ca50 [µM], n")
    for name, r in fca.items():
        a, b = r.summary
        print(
            f"  {name:18s} {a['Tmax']:7.2f} / {b['Tmax']:7.2f}   {a['Ca50']:.3f} / "
            f"{b['Ca50']:.3f}   {a['n']:.2f} / {b['n']:.2f}"
        )
    plot_force_calcium(fca, args.save)
    plot_length_tension(run_length_tension(fca), args.save)

    tw = run_twitches()
    print("Twitch at 2.2 µm: developed tension / Tmax, time to peak [ms], RT50 [ms]")
    for name, (_, m) in tw.items():
        s, Tmax = m[-1], fca[name].summary[-1]["Tmax"]
        print(
            f"  {name:18s} {s['developed'] / Tmax:.2f}  {s['time_to_peak']:5.0f}  {s['RT50']:5.0f}"
        )
    plot_twitches(tw, args.save)

    kt = run_ktr()
    print("ktr [1/s]")
    for name, (_, _, ktr) in kt.items():
        print(f"  {name:18s} {ktr}")
    plot_ktr(kt, args.save)
    plot_complex_modulus(run_complex_modulus(fca), args.save)

    fv = run_force_velocity()
    print("Force-velocity: Vmax [L0/s], a/P0")
    for name, (_, fit) in fv.items():
        if fit["Vmax"] is not None:
            print(f"  {name:18s} {fit['Vmax']:6.2f}  {fit['a_P0']:.2f}")
    plot_force_velocity(fv, args.save)
    plot_calibration(run_calibration(), args.save)
