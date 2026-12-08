"""Time-course protocols: prescribed calcium and length (twitches), and length changes at fixed
calcium: ramps and steps, sinusoids, isovelocity shortening.

Each takes `Cells` already brought to the state to start from (usually held at the starting length,
`Cells.hold`), except `isovelocity`, which builds and holds its own.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..myofilament import FloatArray, Values
from .cells import Cells, ModelFactory


@dataclass
class Trace:
    """A recorded time course: tension and length per cell."""

    t: FloatArray  #: [s] times of the records
    tension: FloatArray  #: [kPa] shape (len(t), cells)
    sl: FloatArray  #: [µm] shape (len(t), cells)


def drive(
    cells: Cells,
    dt: float,
    calcium: npt.ArrayLike,
    sl: npt.ArrayLike,
    dsl: npt.ArrayLike | None = None,
) -> FloatArray:
    """Step through prescribed inputs, one step of dt per row; returns the tension after each step,
    shape (steps, cells).

    `calcium` [µM]: shape (steps,) for all cells alike, or (steps, cells). `sl` [µm], `dsl` [µm/s]:
    a constant (a scalar, or one value per cell) held throughout, or a time course of shape
    (steps, cells) or (steps, 1). `dsl` None lets the model estimate the velocity from the previous
    length. For a twitch, pass a calcium transient on the grid of dt and a constant length; for a
    periodic transient, drive a few beats and keep the last.
    """
    ca = np.asarray(calcium, dtype=float)
    n_steps = ca.shape[0]

    def per_step(x: npt.ArrayLike) -> FloatArray:
        a = np.asarray(x, dtype=float)
        if a.ndim == 2:
            if a.shape[0] != n_steps:
                raise ValueError(f"a time course needs {n_steps} rows, not {a.shape[0]}")
            return a
        return np.broadcast_to(a, (n_steps,) + a.shape)

    L = per_step(sl)
    dL = None if dsl is None else per_step(dsl)
    out = np.empty((n_steps, cells.n))
    for i in range(n_steps):
        out[i] = cells.step(dt, ca[i], L[i], None if dL is None else dL[i])
    return out


def length_segments(
    cells: Cells,
    ca: Values,
    sl_start: Values,
    segments: Sequence[tuple[float, Values]],
    dt: float,
    record_every: int = 1,
    t0: float = 0.0,
    given_velocity: bool = True,
) -> Trace:
    """Drive the length through linear segments at fixed calcium [µM].

    Each segment is (duration [s], end length [µm]), starting where the last one ended (the first at
    `sl_start`); the end length may differ per cell. Within a segment step i sets the length to
    start + (end - start) * (i + 1) / n, so a segment ends exactly on its end length. The velocity
    (end - start) / duration is passed to the model unless `given_velocity` is False (then the model
    estimates it from the previous length). Records every `record_every`-th step; times count from
    t0.
    """
    start = np.broadcast_to(np.asarray(sl_start, dtype=float), (cells.n,)).copy()
    ts: list[float] = []
    Ts: list[FloatArray] = []
    Ls: list[FloatArray] = []
    t, k = t0, 0
    for duration, end in segments:
        stop = np.broadcast_to(np.asarray(end, dtype=float), (cells.n,))
        n = int(round(duration / dt))
        v = (stop - start) / duration
        for i in range(n):
            L = start + (stop - start) * (i + 1) / n
            T = cells.step(dt, ca, L, v if given_velocity else None)
            t += dt
            k += 1
            if k % record_every == 0:
                ts.append(t)
                Ts.append(T.copy())
                Ls.append(L.copy())
        start = stop.copy()
    return Trace(
        np.array(ts), np.array(Ts).reshape(len(ts), cells.n), np.array(Ls).reshape(len(ts), cells.n)
    )


def complex_modulus(
    cells: Cells,
    ca: Values,
    sl0: Values,
    freqs: Sequence[float],
    amplitude: float = 1e-3,
    max_dt: float = 2.5e-3,
    points_per_period: int = 200,
) -> tuple[FloatArray, FloatArray]:
    """Elastic and viscous moduli [kPa per unit strain] from sinusoidal length changes about sl0
    [µm].

    For each frequency [Hz], from the state `cells` is in on entry: SL = sl0 (1 + amplitude sin wt),
    steps of min(period / points_per_period, max_dt), a settling time of max(period, 0.3 s), then 2
    periods (5 for periods under 0.2 s) analysed by least squares on sine, cosine, offset and drift.
    Returns E1 (in phase) and E2 (quadrature), each of shape (len(freqs), cells). The cells end in
    their state on entry.
    """
    state = cells.get_state()
    L0 = np.asarray(sl0, dtype=float)
    E1, E2 = [], []
    for f in freqs:
        cells.set_state(state)
        P = 1.0 / f
        dt = min(P / points_per_period, max_dt)
        settle = max(P, 0.3)
        n_periods = 2 if P >= 0.2 else 5
        n_tot = int(round((settle + n_periods * P) / dt))
        w = 2 * np.pi * f
        t_an, T_an = [], []
        for i in range(n_tot):
            t = (i + 1) * dt
            T = cells.step(
                dt,
                ca,
                L0 * (1 + amplitude * np.sin(w * t)),
                L0 * amplitude * w * np.cos(w * (t - dt / 2)),
            )
            if t > settle:
                t_an.append(t)
                T_an.append(T.copy())
        ta, Ta = np.array(t_an), np.array(T_an)
        M = np.c_[np.sin(w * ta), np.cos(w * ta), np.ones_like(ta), ta - ta.mean()]
        coef = np.linalg.lstsq(M, Ta, rcond=None)[0]
        E1.append(coef[0] / amplitude)
        E2.append(coef[1] / amplitude)
    cells.set_state(state)
    return np.array(E1), np.array(E2)


def isovelocity(
    make: ModelFactory,
    ca: float,
    sl0: float,
    velocities: npt.ArrayLike,
    start: float = 1.1,
    hold: float = 10.0,
    dt: float = 1e-4,
) -> dict[str, Any]:
    """Force at constant shortening velocity, read as each cell passes sl0 [µm].

    One cell per velocity [sl0/s] and one held isometric at sl0 (P0), in one model instance: each
    moving cell is held at `start` * sl0 for `hold` s, then shortened at its velocity to sl0 (the
    last step ends exactly there), where its force is read. With prescribed length there is no
    series elasticity, so no step precedes the ramp. Returns V, P [kPa] per velocity, P0 [kPa] and
    the cells' health.
    """
    V = np.asarray(velocities, dtype=float)
    cells = Cells.build(make, V.size + 1)
    L_start = np.r_[np.full(V.size, start * sl0), sl0]
    cells.hold(ca, L_start, hold)
    v = np.r_[-V * sl0, 0.0]  # [µm/s]
    L = L_start.copy()
    P = np.full(V.size, np.nan)
    t_end = (start - 1.0) * sl0 / (V.min() * sl0) + 0.05
    for _ in range(int(round(t_end / dt))):
        moving = L > sl0 + 1e-12
        L_new = np.where(moving, np.maximum(L + v * dt, sl0), L)
        vel = np.where(moving, (L_new - L) / dt, 0.0)
        T = cells.step(dt, ca, L_new, vel)
        crossed = moving[:-1] & (L_new[:-1] <= sl0 + 1e-12) & ~np.isfinite(P)
        if crossed.any():
            P[crossed] = T[:-1][crossed]
        L = L_new
    return {"V": V, "P": P, "P0": float(cells.tension()[-1]), "health": cells.health()}
