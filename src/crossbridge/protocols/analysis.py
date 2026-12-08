"""Numbers read off simulated curves: force-calcium summaries, twitch timing, tension recovery,
force-velocity."""

from typing import Any

import numpy as np
import numpy.typing as npt

from ..myofilament import FloatArray


def force_calcium_summary(tension: npt.ArrayLike, calcium: npt.ArrayLike) -> dict[str, float]:
    """Tmax, Ca50 [µM] and Hill coefficient n of a force-calcium curve, without a fit.

    `calcium` increasing, its last level saturating: Tmax is the tension there, Ca50 and the 25 and
    75 % levels are interpolated in log calcium, and n = log10(9) / (log10 Ca75 - log10 Ca25), which
    a Hill curve satisfies exactly. NaN where a level is not crossed or Tmax is not positive.
    """
    T = np.asarray(tension, dtype=float)
    Tmax = float(T[-1])
    if not np.isfinite(Tmax) or Tmax <= 0:
        return {"Tmax": Tmax, "Ca50": float("nan"), "n": float("nan")}
    f, x = T / Tmax, np.log10(np.asarray(calcium, dtype=float))

    def at(level: float) -> float:
        j = np.where((f[:-1] < level) & (f[1:] >= level))[0]
        if not j.size:
            return float("nan")
        k = int(j[0])
        return float(x[k] + (level - f[k]) / (f[k + 1] - f[k]) * (x[k + 1] - x[k]))

    x25, x50, x75 = at(0.25), at(0.5), at(0.75)
    return {"Tmax": Tmax, "Ca50": float(10**x50), "n": float(np.log10(9.0) / (x75 - x25))}


def calcium_at_fraction(tension: npt.ArrayLike, calcium: npt.ArrayLike, fraction: float) -> float:
    """Calcium [µM] at which a force-calcium curve reaches `fraction` of its last value
    (interpolated in log calcium); the last calcium for fraction >= 1, NaN if the level is not
    crossed."""
    T = np.asarray(tension, dtype=float)
    ca = np.asarray(calcium, dtype=float)
    if fraction >= 1:
        return float(ca[-1])
    f = T / T[-1]
    k = np.where((f[:-1] < fraction) & (f[1:] >= fraction))[0]
    if not k.size:
        return float("nan")
    j = int(k[0])
    x = np.log10(ca)
    return float(10 ** (x[j] + (fraction - f[j]) / (f[j + 1] - f[j]) * (x[j + 1] - x[j])))


def twitch_metrics(tension: npt.ArrayLike, dt: float) -> dict[str, float]:
    """Developed and diastolic tension [kPa], time to peak, RT50 and RT90 [ms] of one beat sampled
    every dt [s] (the first sample after one step). Relaxation times are counted from the peak; NaN
    if not reached."""
    T = np.asarray(tension, dtype=float)
    ip, dia = int(np.argmax(T)), float(T.min())
    out = {"developed": float(T[ip] - dia), "diastolic": dia, "time_to_peak": (ip + 1) * dt * 1e3}
    for name, frac in (("RT50", 0.5), ("RT90", 0.1)):
        after = np.where(T[ip:] <= dia + frac * (T[ip] - dia))[0]
        out[name] = float(after[0] * dt * 1e3) if after.size else float("nan")
    return out


def rise_times(
    t: npt.ArrayLike, tension: npt.ArrayLike, start: float, end: float
) -> list[float | None]:
    """Times at which tension has covered 50 % and 90 % of the way from `start` to `end` (None if
    never)."""
    t_, T = np.asarray(t, dtype=float), np.asarray(tension, dtype=float)
    out: list[float | None] = []
    for frac in (0.5, 0.9):
        level = start + frac * (end - start)
        k = np.where((T - level) * np.sign(end - start) >= 0)[0]
        out.append(float(t_[k[0]]) if k.size else None)
    return out


def recovery_rate(
    t: npt.ArrayLike, tension: npt.ArrayLike, t0: float | None = None, window: float = 0.1
) -> tuple[float | None, int]:
    """Rate of tension redevelopment (ktr) [1/s]: ln 2 / (time from the minimum to half recovery to
    the final tension), the minimum sought within `window` s after t0 (default: the first time).
    Returns (ktr, index of the minimum); ktr is None if the tension does not recover."""
    t_, T = np.asarray(t, dtype=float), np.asarray(tension, dtype=float)
    early = t_ < (t_[0] if t0 is None else t0) + window
    jmin = int(np.argmin(np.where(early, T, np.inf)))
    Tmin, Tf = T[jmin], T[-1]
    k = np.where((t_ > t_[jmin]) & (T >= Tmin + 0.5 * (Tf - Tmin)))[0]
    ktr = float(np.log(2) / (t_[k[0]] - t_[jmin])) if k.size and Tf > Tmin else None
    return ktr, jmin


def fit_force_velocity(P0: float, force: npt.ArrayLike, velocity: npt.ArrayLike) -> dict[str, Any]:
    """Hill's hyperbola (P + a)(V + b) = (P0 + a) b through isovelocity points, with P0 fixed.

    Uses the points with 2 % of P0 < P < P0. Returns Vmax (in the velocity's units), a/P0 and the
    maximal power of the fitted curve, absolute and over P0; all None with fewer than three points
    or no fit. Needs scipy.
    """
    from scipy.optimize import curve_fit

    none: dict[str, Any] = {"Vmax": None, "a_P0": None, "Pmax": None, "Pmax_norm": None}
    P, V = np.asarray(force, dtype=float), np.asarray(velocity, dtype=float)
    ok = np.isfinite(P) & (P > 0.02 * P0) & (P < P0)
    if ok.sum() < 3 or not P0 > 0:
        return none

    def hyperbola(p: FloatArray, ar: float, b: float) -> FloatArray:  # ar = a / P0
        return b * (1 + ar) / (p / P0 + ar) - b

    try:
        (ar, b), _ = curve_fit(
            hyperbola,
            P[ok],
            V[ok],
            p0=(0.2, 1.0),
            bounds=([1e-4, 1e-4], [10.0, 100.0]),
            maxfev=20000,
        )
    except Exception:
        return none
    p = np.linspace(0, P0, 2001)
    power = p * hyperbola(p, ar, b)
    return {
        "Vmax": float(b / ar),
        "a_P0": float(ar),
        "Pmax": float(power.max()),
        "Pmax_norm": float(power.max() / P0),
    }
