import numpy as np
import pytest

from crossbridge import MODEL_REGISTRY, RDQ18, Land2017, Musgrave2025, Myofilament
from crossbridge.protocols import (
    Cells,
    calcium_at_fraction,
    complex_modulus,
    fit_force_velocity,
    force_calcium,
    force_calcium_summary,
    isovelocity,
    length_segments,
    length_tension,
    recovery_rate,
    twitch_metrics,
)

# --- analysis


def test_force_calcium_summary_reads_a_hill_curve():
    ca = np.logspace(-2, 2, 400)
    T = 50.0 / (1 + (0.8 / ca) ** 3.2)
    T = T / T[-1] * 50.0  # make the last level the maximum exactly
    s = force_calcium_summary(T, ca)
    assert s["Tmax"] == 50.0
    assert s["Ca50"] == pytest.approx(0.8, rel=2e-3)
    assert s["n"] == pytest.approx(3.2, rel=5e-3)
    assert calcium_at_fraction(T, ca, 0.5) == pytest.approx(s["Ca50"])


def test_force_calcium_summary_without_activation():
    s = force_calcium_summary(np.zeros(5), np.logspace(-1, 1, 5))
    assert np.isnan(s["Ca50"]) and np.isnan(s["n"])


def test_twitch_metrics():
    dt = 1e-3
    t = np.arange(1000) * dt
    T = 1.0 + 9.0 * np.where(t < 0.1, t / 0.1, np.exp(-(t - 0.1) / 0.05))
    m = twitch_metrics(T, dt)
    assert m["developed"] == pytest.approx(9.0, rel=1e-3)
    assert m["time_to_peak"] == pytest.approx(100.0, abs=1.0)
    assert m["RT50"] == pytest.approx(1e3 * 0.05 * np.log(2), abs=1.0)


def test_recovery_rate():
    t = np.linspace(0, 1, 10001)
    T = 1 - 0.8 * np.exp(-12.0 * t)
    ktr, j = recovery_rate(t, T)
    assert j == 0 and ktr == pytest.approx(12.0, rel=1e-3)


def test_fit_force_velocity_recovers_a_hyperbola():
    P0, ar, b = 40.0, 0.3, 1.2
    P = np.linspace(2.0, 38.0, 12)
    V = b * (1 + ar) / (P / P0 + ar) - b
    r = fit_force_velocity(P0, P, V)
    assert r["a_P0"] == pytest.approx(ar, rel=1e-6)
    assert r["Vmax"] == pytest.approx(b / ar, rel=1e-6)


# --- protocols


def test_force_calcium_matches_the_documented_land2017_values():
    # plugins/crossbridge/skills/crossbridge-models/experiments.md: 41.5 / 46.2 / 53.7 kPa after 2 s
    pCa = np.linspace(7.0, 4.5, 26)
    fca = force_calcium(lambda n: Land2017(n), 10.0 ** (-pCa) * 1e6, [1.9, 2.0, 2.2], hold=2.0)
    assert [round(s["Tmax"], 1) for s in fca.summary] == [41.5, 46.2, 53.7]
    assert fca.tension.shape == (3, 26) and not fca.health["nonfinite"]


def test_force_calcium_of_a_wrapped_model():
    ca = np.logspace(-1, 1.5, 12)
    raw = force_calcium(lambda n: Land2017(n), ca, 2.0, hold=1.0)
    wrapped = force_calcium(lambda n: Myofilament(Land2017(n), force_scale=2.0), ca, 2.0, hold=1.0)
    np.testing.assert_allclose(wrapped.tension, 2.0 * raw.tension, rtol=1e-14)


def test_length_tension_rises_with_length_at_saturating_calcium():
    T, health = length_tension(lambda n: Land2017(n), [1.9, 2.0, 2.1, 2.2], [30.0], hold=1.0)
    assert T.shape == (1, 4) and np.all(np.diff(T[0]) > 0)


def test_length_segments_reproduce_a_hand_written_ramp():
    # the quick stretch of demo/reproduce_figures_land2017.py (Fig C), velocity left to the model
    hand = Land2017(1)
    cells = Cells(Land2017(1))
    for m in (hand, cells.model):
        for _ in range(3000):
            m.advance_step(1e-4, 3.0, np.array([1.9]))
    SL1 = 1.9 * 1.01
    ref = []
    for i in range(100):
        hand.advance_step(1e-4, 3.0, np.array([1.9 + (SL1 - 1.9) * (i + 1) / 100]))
        ref.append(hand.get_active_tension()[0])
    for _ in range(50):
        hand.advance_step(1e-4, 3.0, np.array([SL1]))
        ref.append(hand.get_active_tension()[0])
    tr = length_segments(cells, 3.0, 1.9, [(0.01, SL1), (0.005, SL1)], 1e-4, given_velocity=False)
    np.testing.assert_array_equal(tr.tension[:, 0], ref)
    assert tr.sl[99, 0] == SL1 and tr.t[-1] == pytest.approx(0.015)


def test_quick_stretch_is_biphasic():
    cells = Cells(Land2017(1))
    cells.hold(3.0, 1.9, 3.0)
    T0 = cells.tension()[0]
    tr = length_segments(cells, 3.0, 1.9, [(0.005, 1.9 * 1.01), (0.5, 1.9 * 1.01)], 1e-4)
    T = tr.tension[:, 0]
    peak = int(np.argmax(T))
    assert T[peak] > T0 and T[peak:].min() < T[-1]  # jump, dip below the new steady state, recovery


def test_complex_modulus_is_linear_and_restores_the_state():
    cells = Cells(Musgrave2025(1))
    cells.hold(2.0, 2.2, 2.0)
    state_T = cells.tension().copy()
    E1a, E2a = complex_modulus(cells, 2.0, 2.2, [1.0, 10.0], amplitude=1e-3)
    E1b, E2b = complex_modulus(cells, 2.0, 2.2, [1.0, 10.0], amplitude=5e-4)
    np.testing.assert_allclose(E1a, E1b, rtol=2e-2)
    np.testing.assert_allclose(E2a, E2b, rtol=2e-2, atol=1e-2 * np.abs(E1a).max())
    np.testing.assert_array_equal(cells.tension(), state_T)
    assert np.all(E1a > 0)


def test_isovelocity_force_falls_with_velocity():
    # Land2017; not Musgrave2025, whose force rises at low velocities (the ramp starts at the longer
    # 1.1 sl0)
    r = isovelocity(lambda n: Land2017(n), 30.0, 2.0, [0.05, 0.5, 2.0], hold=2.0)
    assert np.all(np.diff(r["P"]) < 0) and r["P"][0] < r["P0"]


def test_cells_health_records_the_lowest_tension():
    cells = Cells(Land2017(2))
    cells.hold([0.1, 2.0], 2.0, 0.5)
    assert (
        cells.health()["min_T"] == pytest.approx(cells.tension().min(), abs=1.0)
        and not cells.nonfinite
    )


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_every_model_runs_through_the_protocols(name):
    # isinstance on a Protocol checks only that the attributes exist; this drives each model
    make = MODEL_REGISTRY[name]
    cells = Cells(make(2))
    cells.hold([0.1, 2.0], 2.1, 0.01)
    assert np.all(np.isfinite(cells.tension())) and np.all(np.isfinite(cells.stiffness()))
    fca = force_calcium(make, [0.1, 2.0], 2.1, hold=0.01)
    assert fca.tension.shape == (1, 2) and not fca.health["nonfinite"]


def test_cells_strain_reference_needs_sl0():
    with pytest.raises(ValueError, match="SL0"):
        Cells(RDQ18(1), strain_reference=2.0)


def test_cells_stiffness_per_strain_reference():
    cells, ref = Cells(Land2017(1), strain_reference=1.9), Cells(Land2017(1))
    for c in (cells, ref):
        c.hold(2.0, 2.0, 0.5)
    np.testing.assert_allclose(cells.stiffness(), ref.stiffness() * 1.9 / 1.8, rtol=1e-14)
