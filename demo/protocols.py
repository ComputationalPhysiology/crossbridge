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
# | Tension redevelopment (ktr) | `length_segments` | `recovery_rate`, `Cells.health` |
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
# Each figure is shown below its section and saved as a PNG file in the current folder; run as a
# script without a display (or with `MPLBACKEND=Agg`), it only saves them:
#
# ```bash
# MPLBACKEND=Agg python demo/protocols.py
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
COLORS = dict(zip(MODELS, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
# µM, increasing; the last level saturates every model here
CALCIUM = np.logspace(-1.5, 1.5, 40)
CA_MAX = float(CALCIUM[-1])
LENGTHS = [1.9, 2.2]  # µm
SL = 2.2  # µm, the length of the dynamic protocols
HOLD = 3.0  # s to steady state


def save_and_show(fig, fname):
    """Show the figure (inline in the docs) and save it as `fname` in the current folder."""
    fig.tight_layout()
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# %% [markdown]
# ## Force-calcium at two lengths
#
# `force_calcium` puts one cell per (length, calcium) pair in one model instance and holds them
# until steady. Its result carries `force_calcium_summary` per length: Tmax, Ca50 and the Hill
# coefficient read off the curve without a fit. Length-dependent activation shows as a lower Ca50
# at the longer length.

# %%
fca = {name: force_calcium(make, CALCIUM, LENGTHS, hold=HOLD) for name, make in MODELS.items()}

print("Force-calcium at 1.9 / 2.2 µm: Tmax [kPa], Ca50 [µM], n")
for name, r in fca.items():
    a, b = r.summary
    print(
        f"  {name:18s} {a['Tmax']:7.2f} / {b['Tmax']:7.2f}   {a['Ca50']:.3f} / "
        f"{b['Ca50']:.3f}   {a['n']:.2f} / {b['n']:.2f}"
    )

fig, ax = plt.subplots(figsize=(6, 4.5))
for name, r in fca.items():
    Tmax = r.summary[-1]["Tmax"]
    ax.semilogx(CALCIUM, r.tension[0] / Tmax, "--", color=COLORS[name])
    ax.semilogx(CALCIUM, r.tension[1] / Tmax, "-", color=COLORS[name], label=name)
ax.set_xlabel("[Ca²⁺] [µM]")
ax.set_ylabel("T / Tmax at 2.2 µm")
ax.set_title("Steady force-calcium at 2.2 µm and 1.9 µm (dashed)")
ax.legend(fontsize="small")
ax.grid(True, alpha=0.2)
save_and_show(fig, "protocols_force_calcium.png")

# %% [markdown]
# The Ca50 at 2.2 µm is the half-activating calcium of the protocols below, and the Tmax at
# 2.2 µm their unit of tension.

# %%
CA50 = {name: r.summary[LENGTHS.index(SL)]["Ca50"] for name, r in fca.items()}
TMAX = {name: r.summary[LENGTHS.index(SL)]["Tmax"] for name, r in fca.items()}

# %% [markdown]
# ## Length-tension
#
# `length_tension` holds one cell per (calcium, length) pair: steady tension against length at
# saturating calcium and at each model's Ca50 of 2.2 µm. Length matters more at partial
# activation.

# %%
SL_RANGE = np.linspace(1.7, 2.4, 15)

fig, ax = plt.subplots(figsize=(6, 4.5))
for name, make in MODELS.items():
    T, _ = length_tension(make, SL_RANGE, [CA50[name], CA_MAX], hold=HOLD)
    ax.plot(SL_RANGE, T[1] / TMAX[name], "-", color=COLORS[name], label=name)
    ax.plot(SL_RANGE, T[0] / TMAX[name], "--", color=COLORS[name])
ax.set_xlabel("SL [µm]")
ax.set_ylabel("T / Tmax at 2.2 µm")
ax.set_title("Steady length-tension at saturating calcium and at Ca50 (dashed)")
ax.legend(fontsize="small")
ax.grid(True, alpha=0.2)
save_and_show(fig, "protocols_length_tension.png")

# %% [markdown]
# ## Twitches
#
# `drive` steps the cells through prescribed calcium and length, one row per step. Here one cell
# per length gets the same calcium transient (`calcium_trace`). `Cells.hold` first brings them to
# rest at diastolic calcium, a first beat is discarded, and `twitch_metrics` reads developed
# tension, time to peak and relaxation times off the second. Time to peak counts from the start
# of the beat, which is 50 ms before the calcium rises.

# %%
DT_TWITCH = 1e-3
T_BEAT = np.arange(1, 1001) * DT_TWITCH  # s: one beat sampled after each step
CA_BEAT = calcium_trace(T_BEAT, c0=0.1, cmax=1.5, tau1=0.02, tau2=0.13, t0=0.05)
TWITCH_LENGTHS = [1.9, 2.05, 2.2]

fig, axes = plt.subplots(1, len(MODELS) + 1, figsize=(16, 3.8))
axes[0].plot(T_BEAT * 1e3, CA_BEAT, color="black")
axes[0].set_ylabel("[Ca²⁺] [µM]")
axes[0].set_title("calcium")
print("Twitch at 2.2 µm: developed tension / Tmax, time to peak [ms], RT50 [ms]")
for ax, (name, make) in zip(axes[1:], MODELS.items()):
    cells = Cells.build(make, len(TWITCH_LENGTHS))
    cells.hold(CA_BEAT[0], TWITCH_LENGTHS, HOLD)
    drive(cells, DT_TWITCH, CA_BEAT, TWITCH_LENGTHS)  # the first beat, discarded
    T = drive(cells, DT_TWITCH, CA_BEAT, TWITCH_LENGTHS)
    m = twitch_metrics(T[:, -1], DT_TWITCH)
    print(
        f"  {name:18s} {m['developed'] / TMAX[name]:.2f}  {m['time_to_peak']:5.0f}  {m['RT50']:5.0f}"
    )
    for j, sl in enumerate(TWITCH_LENGTHS):
        ax.plot(T_BEAT * 1e3, T[:, j] / T.max(), label=f"{sl} µm")
    ax.set_title(f"{name}\nRT50 at 2.2 µm: {m['RT50']:.0f} ms")
axes[1].set_ylabel("T / its maximum")
axes[1].legend(fontsize="small")
for ax in axes:
    ax.set_xlabel("t [ms]")
    ax.grid(True, alpha=0.2)
save_and_show(fig, "protocols_twitches.png")

# %% [markdown]
# ## Tension redevelopment (ktr)
#
# A release-restretch at saturating calcium through `length_segments`, each segment (duration,
# end length): the cell shortens by 20 % in 1 ms, stays there 20 ms, is stretched to 105 % for
# 4 ms and returns to its length. `recovery_rate` reads ktr = ln 2 / (time from the minimum to
# half recovery) from the redevelopment, plotted here from the return. Land2017's tension does not
# fall near zero on the return but overshoots, dips and recovers slowly (the biphasic response of
# its paper), so its number is the rate of that slow phase rather than a classical ktr.
#
# Marzban2020 is left out. Its crossbridges carry their strain as second-order moments, and that
# closure does not hold for length changes this fast: shortening at 440 µm/s and restretching at
# 550 µm/s, its tension falls to about five times its isometric value *below* zero, at any step
# size, so its redevelopment would be read from a state the model cannot represent. Its ktr is
# measured instead by detaching every crossbridge through `get_state`/`set_state`, as
# `reproduce_figures_tewari2016.py` does for Tewari2016 (Figs. 4 and H.1). `Cells.health()`
# records the lowest tension each model reached, printed here relative to the isometric tension
# T0, so that such a breakdown shows.

# %%
KTR_MODELS = {name: make for name, make in MODELS.items() if name != "Marzban2020"}

KTR_SEGMENTS = [
    (1e-3, 0.8 * SL),
    (20e-3, 0.8 * SL),
    (1e-3, 1.05 * SL),
    (4e-3, 1.05 * SL),
    (1e-3, SL),
    (1.0, SL),
]
T_BACK = sum(d for d, _ in KTR_SEGMENTS[:-1])  # s: the end of the last length change

fig, ax = plt.subplots(figsize=(6, 4.5))
print("ktr [1/s], lowest tension during the protocol / T0")
for name, make in KTR_MODELS.items():
    cells = Cells.build(make, 1)
    T0 = cells.hold(CA_MAX, SL, HOLD)[0]
    tr = length_segments(cells, CA_MAX, SL, KTR_SEGMENTS, 1e-4)
    after = tr.t >= T_BACK - 1e-9
    ktr, _ = recovery_rate(tr.t[after], tr.tension[after, 0], t0=T_BACK)
    print(f"  {name:18s} {ktr:7.1f}  {cells.health()['min_T'] / T0:+.2f}")
    label = f"{name}: ktr {ktr:.1f} /s" if ktr else f"{name}: no recovery"
    ax.plot((tr.t[after] - T_BACK) * 1e3, tr.tension[after, 0] / tr.tension[-1, 0], label=label)
ax.set_xlim(0, 300)
ax.set_xlabel("time after the return to 2.2 µm [ms]")
ax.set_ylabel("T / final tension")
ax.set_title("Tension redevelopment after release-restretch, saturating calcium")
ax.legend(fontsize="small")
ax.grid(True, alpha=0.2)
save_and_show(fig, "protocols_ktr.png")

# %% [markdown]
# ## Complex modulus
#
# Sinusoidal length changes of 0.1 % from 0.5 to 50 Hz at half activation: the in-phase (elastic)
# and quadrature (viscous) moduli per unit strain, relative to the isometric tension.
# `complex_modulus` starts each frequency from the state the cells had on entry.

# %%
FREQS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
for name, make in MODELS.items():
    cells = Cells.build(make, 1)
    T0 = cells.hold(CA50[name], SL, HOLD)[0]
    E1, E2 = complex_modulus(cells, CA50[name], SL, FREQS)
    axes[0].semilogx(FREQS, E1[:, 0] / T0, "o-", label=name)
    axes[1].semilogx(FREQS, E2[:, 0] / T0, "o-", label=name)
axes[0].set_ylabel("elastic modulus / T0")
axes[1].set_ylabel("viscous modulus / T0")
for ax in axes:
    ax.set_xlabel("frequency [Hz]")
    ax.grid(True, alpha=0.2)
axes[0].legend(fontsize="small")
fig.suptitle("Complex modulus at half activation, 0.1 % amplitude")
save_and_show(fig, "protocols_complex_modulus.png")

# %% [markdown]
# ## Force-velocity
#
# `isovelocity` builds one cell per velocity and one isometric cell: each moving cell shortens
# from 1.1 L0 to L0 = 2.0 µm at its own velocity, and its force is read at L0.
# `fit_force_velocity` fits Hill's hyperbola with P0 fixed and reports Vmax, a/P0 and the maximal
# power.

# %%
VELOCITIES = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 4.0])  # [L0/s]

fig, ax = plt.subplots(figsize=(6, 4.5))
p = np.linspace(0, 1, 101)
print("Force-velocity: Vmax [L0/s], a/P0")
for name, make in MODELS.items():
    r = isovelocity(make, CA_MAX, 2.0, VELOCITIES, hold=HOLD)
    fit = fit_force_velocity(r["P0"], r["P"], VELOCITIES)
    ax.plot(r["P"] / r["P0"], VELOCITIES, "o", color=COLORS[name], label=name)
    if fit["Vmax"] is not None:
        print(f"  {name:18s} {fit['Vmax']:6.2f}  {fit['a_P0']:.2f}")
        ar = fit["a_P0"]
        b = fit["Vmax"] * ar
        ax.plot(p, b * (1 + ar) / (p + ar) - b, "-", color=COLORS[name], alpha=0.6)
ax.set_ylim(0, 1.1 * VELOCITIES.max())
ax.set_xlabel("P / P0")
ax.set_ylabel("shortening velocity [L0/s]")
ax.set_title("Isovelocity force-velocity at saturating calcium\n(lines: fitted hyperbolas)")
ax.legend(fontsize="small")
ax.grid(True, alpha=0.2)
save_and_show(fig, "protocols_force_velocity.png")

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

fig, ax = plt.subplots(figsize=(6, 4.5))
for c, f in SCALES:

    def make(n, c=c, f=f):
        return Myofilament(Land2017(n), ca_scale=c, force_scale=f)

    r = force_calcium(make, CALCIUM, SL, hold=HOLD)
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
save_and_show(fig, "protocols_calibration.png")
