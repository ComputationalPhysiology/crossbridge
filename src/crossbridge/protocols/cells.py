"""`Cells`: a model driven by prescribed calcium and sarcomere length, with a record of its
health."""

from collections.abc import Callable
from typing import Any

import numpy as np

from ..myofilament import ActivationModel, FloatArray, Values

#: Builds a model of n cells. Protocols that need fresh cells take one,
#: e.g. ``lambda n: Land2017(n)``.
ModelFactory = Callable[[int], ActivationModel]


class Cells:
    """The cells of one model instance, driven by calcium [µM] and sarcomere length [µm].

    Every input is a scalar for all cells or one value per cell. `Cells` records the lowest tension
    it has seen and whether any tension was not finite (`health`), so that a protocol can report a
    model that went wrong without stopping.

    Parameters
    ----------
    model
        Any model with the :class:`~crossbridge.myofilament.ActivationModel` interface.
    strain_reference
        [µm] Length that `stiffness` is per unit strain of: it returns d(dTa/dt)/d(dε/dt) with
        ε = SL / strain_reference. Default: the model's own `SL0` (the model's
        `get_active_stiffness`). A model without `SL0` (RDQ18, whose stiffness is zero) takes
        only the default.
    """

    def __init__(self, model: ActivationModel, strain_reference: float | None = None) -> None:
        self.model = model
        self.n = model.num_cells
        if strain_reference is None:
            self._ka = 1.0
        elif "SL0" not in model.p:
            raise ValueError(
                "strain_reference needs the model's SL0, the length its get_active_stiffness is "
                "per unit strain of, and this model's parameters have none"
            )
        else:
            self._ka = strain_reference / float(model.p["SL0"])
        self.min_tension = np.inf
        self.nonfinite = False

    @classmethod
    def build(cls, make: ModelFactory, n: int, strain_reference: float | None = None) -> "Cells":
        """Cells of a new model of n cells, from a factory."""
        return cls(make(n), strain_reference)

    def _per_cell(self, x: Values) -> FloatArray:
        return np.broadcast_to(np.asarray(x, dtype=float), (self.n,)).copy()

    def step(self, dt: float, ca: Values, sl: Values, dsl: Values | None = 0.0) -> FloatArray:
        """Advance by dt [s] at calcium ca [µM], length sl [µm] and length rate dsl [µm/s] (None
        lets the model estimate it from the previous length). Returns the tension [kPa] after the
        step."""
        self.model.advance_step(
            dt, self._per_cell(ca), self._per_cell(sl), None if dsl is None else self._per_cell(dsl)
        )
        T = self.model.get_active_tension()
        if not np.all(np.isfinite(T)):
            self.nonfinite = True
        else:
            self.min_tension = min(self.min_tension, float(T.min()))
        return T

    def hold(self, ca: Values, sl: Values, duration: float, dt: float = 1e-3) -> FloatArray:
        """Hold calcium and length for `duration` [s] in steps of dt; returns the final tension."""
        n_steps = int(round(duration / dt))
        if n_steps < 1:
            raise ValueError(f"duration {duration} s is shorter than one step of {dt} s")
        for _ in range(n_steps):
            T = self.step(dt, ca, sl)
        return T

    def tension(self) -> FloatArray:
        """Active tension [kPa] per cell."""
        return np.asarray(self.model.get_active_tension(), dtype=float)

    def stiffness(self) -> FloatArray:
        """Reported active stiffness [kPa] per unit strain of `strain_reference`."""
        return self._ka * np.asarray(self.model.get_active_stiffness(), dtype=float)

    def get_state(self) -> Any:
        return self.model.get_state()

    def set_state(self, state: Any) -> None:
        self.model.set_state(state)

    def health(self) -> dict[str, Any]:
        """The lowest finite tension seen [kPa] (None before any) and whether any tension was not
        finite."""
        return {
            "min_T": None if not np.isfinite(self.min_tension) else self.min_tension,
            "nonfinite": self.nonfinite,
        }
