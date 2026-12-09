"""
Experimental protocols for any model with the :class:`~crossbridge.myofilament.ActivationModel`
interface.

Calcium is prescribed in µM, sarcomere length in µm, time in s; tension comes back in kPa.

* :class:`Cells` drives one model instance and records its health; most protocols take one.
* Steady state (:mod:`.steady`): :func:`force_calcium`, :func:`length_tension`.
* Time courses (:mod:`.length`): :func:`drive` (prescribed calcium and length: twitches).
* Length changes at fixed calcium (:mod:`.length`): :func:`length_segments` (ramps, steps,
  release-restretch), :func:`complex_modulus` (sinusoids), :func:`isovelocity` (force-velocity).
* Reading the results (:mod:`.analysis`): :func:`force_calcium_summary`,
  :func:`calcium_at_fraction`, :func:`twitch_metrics`, :func:`rise_times`, :func:`recovery_rate`
  (ktr), :func:`fit_force_velocity`.

Protocols that need a fresh model of a given size take a factory, `make(n) -> model`::

    from crossbridge import Land2017
    from crossbridge.protocols import force_calcium

    calcium = np.logspace(-1, 1.5, 30)
    fca = force_calcium(lambda n: Land2017(n), calcium, sl=[1.9, 2.2], hold=3.0)
    fca.summary[1]["Ca50"]  # [µM] at 2.2 µm
"""

from .analysis import (
    calcium_at_fraction,
    fit_force_velocity,
    force_calcium_summary,
    recovery_rate,
    rise_times,
    twitch_metrics,
)
from .cells import Cells, ModelFactory
from .length import Trace, complex_modulus, drive, isovelocity, length_segments
from .steady import ForceCalcium, force_calcium, length_tension

__all__ = [
    "Cells",
    "ForceCalcium",
    "ModelFactory",
    "Trace",
    "calcium_at_fraction",
    "complex_modulus",
    "drive",
    "fit_force_velocity",
    "force_calcium",
    "force_calcium_summary",
    "isovelocity",
    "length_segments",
    "length_tension",
    "recovery_rate",
    "rise_times",
    "twitch_metrics",
]
