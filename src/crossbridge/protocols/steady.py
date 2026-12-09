"""Steady-state protocols: hold calcium and length until the tension settles."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ..myofilament import FloatArray
from .analysis import force_calcium_summary
from .cells import Cells, ModelFactory


@dataclass
class ForceCalcium:
    """Steady tension on a grid of lengths and calcium levels."""

    sl: FloatArray  #: [µm] lengths
    calcium: FloatArray  #: [µM] calcium levels, increasing
    tension: FloatArray  #: [kPa] shape (len(sl), len(calcium))
    summary: list[dict[str, float]] = field(
        default_factory=list
    )  #: force_calcium_summary per length
    health: dict[str, Any] = field(default_factory=dict)


def force_calcium(
    make: ModelFactory,
    calcium: npt.ArrayLike,
    sl: npt.ArrayLike,
    hold: float = 10.0,
    dt: float = 1e-3,
) -> ForceCalcium:
    """Steady force-calcium curves: one cell per (length, calcium) pair, all in one model instance,
    held for `hold` seconds in steps of dt. The last calcium level should saturate (`summary` reads
    Tmax there).

    Check that `hold` is long enough for the model: double it and compare.
    """
    ca = np.asarray(calcium, dtype=float)
    L = np.atleast_1d(np.asarray(sl, dtype=float))
    cells = Cells.build(make, ca.size * L.size)
    cells.hold(np.tile(ca, L.size), np.repeat(L, ca.size), hold, dt)
    T = cells.tension().reshape(L.size, ca.size)
    return ForceCalcium(L, ca, T, [force_calcium_summary(t, ca) for t in T], cells.health())


def length_tension(
    make: ModelFactory,
    sl: npt.ArrayLike,
    calcium: npt.ArrayLike,
    hold: float = 10.0,
    dt: float = 1e-3,
) -> tuple[FloatArray, dict[str, Any]]:
    """Steady tension [kPa] against length at each calcium level: shape (len(calcium), len(sl)), and
    the cells' health. One model instance, one cell per pair."""
    L = np.atleast_1d(np.asarray(sl, dtype=float))
    ca = np.atleast_1d(np.asarray(calcium, dtype=float))
    cells = Cells.build(make, ca.size * L.size)
    cells.hold(np.repeat(ca, L.size), np.tile(L, ca.size), hold, dt)
    return cells.tension().reshape(ca.size, L.size), cells.health()
