"""
A model behind calibration factors: :class:`Myofilament`, and the interface every model offers,
:class:`ActivationModel`.

`ActivationModel` is a :class:`typing.Protocol`: the part of `CardiacActivationModel`'s interface
that a caller needs to drive a model and read it. Every class in this package satisfies it, and so
does any model written elsewhere with the same methods, without subclassing anything here.

`Myofilament` wraps a model with three generic calibration factors, which need no knowledge of the
model's equations, and satisfies `ActivationModel` itself, so that a wrapped model goes wherever a
model goes (the :mod:`crossbridge.protocols`, a coupling loop):

* `ca_scale`    the model sees `ca_scale * Ca`: a shift of its calcium sensitivity;
* `force_scale` its tension and active stiffness are multiplied by it;
* `rate_scale`  every rate of the model is multiplied by it, by advancing the model
  `rate_scale * dt` per step with the velocity divided by `rate_scale` (so that a given length
  change strains the crossbridges as before).

A second model, `buffer`, can be run alongside on the same unscaled calcium and length, to report
the calcium binding rate instead of the model: a cell model coupled to several myofilament models
then gets the same troponin buffering from each, so that a comparison isolates their mechanics.

For a coupled mechanics solver, `advance` and `stiffness_per_stretch` work in stretch,
`SL = SL_ref * stretch`.
"""

from collections.abc import Mapping
from typing import Any, Protocol, TypeAlias, TypedDict, runtime_checkable

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]
#: a value for every cell, or one value for all of them
Values: TypeAlias = float | npt.ArrayLike


@runtime_checkable
class ActivationModel(Protocol):
    """What it takes to drive a model and read it. Times in s, calcium in µM, lengths in µm, tension
    in kPa.

    `get_active_stiffness()` is per unit `SL / p["SL0"]` (`p` may lack `SL0` where the stiffness
    is zero, as in RDQ18). Optional methods that callers look up when
    present: `bound_calcium_fraction()`, `get_atp_hydrolysis_rate()`.
    """

    @property
    def num_cells(self) -> int: ...

    @property
    def p(self) -> Mapping[str, Any]: ...

    def advance_step(self, dt: float, Ca_val: Any, SL_vals: Any, dSL_vals: Any = None) -> None: ...

    def get_active_tension(self) -> FloatArray: ...

    def get_active_stiffness(self) -> FloatArray: ...

    def get_calcium_binding_rate(self) -> FloatArray: ...

    def get_state(self) -> Any: ...

    def set_state(self, state: Any) -> None: ...


class MyofilamentState(TypedDict):
    """A snapshot of a Myofilament: the model's state and the buffer model's (None without one)."""

    model: Any
    buffer: Any


class Myofilament:
    """`model` with calibration factors and an optional calcium buffer model (module docstring).

    Parameters
    ----------
    model
        Any model with the :class:`ActivationModel` interface.
    ca_scale, force_scale, rate_scale
        Calibration factors (module docstring); 1 leaves the model as it is.
    buffer
        A model run alongside on the unscaled calcium and length, whose calcium binding rate is
        reported instead of `model`'s. None reports `model`'s own.
    SL_ref
        [µm] Sarcomere length at stretch 1, for `advance` and `stiffness_per_stretch`. Default: the
        model's `SL0`; a model without one (RDQ18) needs it for those two methods only.
    """

    def __init__(
        self,
        model: ActivationModel,
        ca_scale: float = 1.0,
        force_scale: float = 1.0,
        rate_scale: float = 1.0,
        buffer: ActivationModel | None = None,
        SL_ref: float | None = None,
    ) -> None:
        self.model = model
        self.buffer = buffer
        self.ca_scale, self.force_scale, self.rate_scale = ca_scale, force_scale, rate_scale
        if SL_ref is None and "SL0" in model.p:
            SL_ref = float(model.p["SL0"])
        self.SL_ref = SL_ref

    # --- the ActivationModel interface

    @property
    def num_cells(self) -> int:
        return self.model.num_cells

    @property
    def p(self) -> Mapping[str, Any]:
        """The wrapped model's parameters."""
        return self.model.p

    def advance_step(self, dt: float, Ca_val: Any, SL_vals: Any, dSL_vals: Any = None) -> None:
        """Advance by dt [s] at calcium [µM], sarcomere length [µm] and its rate [µm/s] (None:
        estimated by each model from the previous length)."""
        s = self.rate_scale
        Ca = np.asarray(Ca_val)
        dSL = None if dSL_vals is None else np.asarray(dSL_vals)
        self.model.advance_step(
            s * dt, self.ca_scale * Ca, SL_vals, None if dSL is None else dSL / s
        )
        if self.buffer is not None:
            self.buffer.advance_step(dt, Ca, SL_vals, dSL)

    def get_active_tension(self) -> FloatArray:
        return self.force_scale * self.model.get_active_tension()

    def get_active_stiffness(self) -> FloatArray:
        """d(dTa/dt) / d(dLambda/dt) [kPa], per unit Lambda = SL / p["SL0"] (the wrapped
        model's)."""
        return self.force_scale * self.model.get_active_stiffness()

    def get_calcium_binding_rate(self) -> FloatArray:
        """Rate of change of the calcium-bound fraction of troponin [1/s], mean over the last step:
        the buffer model's if there is one."""
        if self.buffer is not None:
            return self.buffer.get_calcium_binding_rate()
        return self.rate_scale * self.model.get_calcium_binding_rate()

    def get_state(self) -> MyofilamentState:
        return {
            "model": self.model.get_state(),
            "buffer": None if self.buffer is None else self.buffer.get_state(),
        }

    def set_state(self, state: MyofilamentState) -> None:
        self.model.set_state(state["model"])
        if self.buffer is not None:
            self.buffer.set_state(state["buffer"])

    # --- optional readers

    def bound_calcium_fraction(self) -> FloatArray:
        """The calcium-bound fraction of troponin: the buffer model's if there is one."""
        source = self.buffer if self.buffer is not None else self.model
        return np.asarray(source.bound_calcium_fraction(), dtype=np.float64)  # type: ignore[attr-defined]

    def get_atp_hydrolysis_rate(self) -> FloatArray:
        """ATP hydrolysis rate [1/s] per head; NaN for a model without one."""
        f = getattr(self.model, "get_atp_hydrolysis_rate", None)
        if f is None:
            return np.full(self.num_cells, np.nan)
        return self.rate_scale * np.asarray(f(), dtype=np.float64)

    def set_metabolites(self, **values: Any) -> None:
        """The model's `set_metabolites` (MgATP, MgADP, Pi [mM], pH; a number or one value per
        cell); the buffer model keeps its own. Raises `ValueError` for a model without them."""
        f = getattr(self.model, "set_metabolites", None)
        if f is None:
            if values:
                raise ValueError(f"{type(self.model).__name__} has no set_metabolites")
            return
        f(**values)

    # --- in stretch, for mechanics

    def _sl_ref(self) -> float:
        if self.SL_ref is None:
            raise ValueError(
                "the model's parameters have no SL0: give Myofilament an SL_ref to work in stretch"
            )
        return self.SL_ref

    def advance(self, dt: float, Ca: Values, stretch: Values, dstretch_dt: Values) -> None:
        """Advance by dt [s] at calcium [µM], stretch (SL / SL_ref) and stretch rate [1/s]."""
        L = self._sl_ref()
        self.advance_step(dt, Ca, L * np.asarray(stretch), L * np.asarray(dstretch_dt))

    def stiffness_per_stretch(self) -> FloatArray:
        """d(dTa/dt) / d(dstretch/dt) [kPa], per unit stretch SL / SL_ref."""
        Ka = self.get_active_stiffness()
        if "SL0" not in self.model.p:  # no length scale: the model's stiffness is zero (RDQ18)
            return Ka
        return Ka * (self._sl_ref() / float(self.model.p["SL0"]))
