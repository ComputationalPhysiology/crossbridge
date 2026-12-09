import numpy as np
import pytest

from crossbridge import (
    MODEL_REGISTRY,
    ActivationModel,
    Land2017,
    Musgrave2025,
    Myofilament,
    calcium_trace,
)


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_every_model_satisfies_the_protocol(name):
    assert isinstance(MODEL_REGISTRY[name](2), ActivationModel)


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_every_model_runs_behind_myofilament(name):
    # isinstance on a Protocol checks only that the attributes exist; this drives each model,
    # RDQ18 included, whose parameters have no SL0
    raw, m = MODEL_REGISTRY[name](2), Myofilament(MODEL_REGISTRY[name](2), force_scale=2.0)
    for _ in range(5):
        raw.advance_step(1e-3, 1.0, 2.1, 0.0)
        m.advance_step(1e-3, 1.0, 2.1, 0.0)
    np.testing.assert_allclose(m.get_active_tension(), 2.0 * raw.get_active_tension(), rtol=1e-14)
    np.testing.assert_allclose(
        m.get_active_stiffness(), 2.0 * raw.get_active_stiffness(), rtol=1e-14
    )


def test_stretch_interface_needs_sl_ref_without_sl0():
    from crossbridge import RDQ18

    with pytest.raises(ValueError, match="SL_ref"):
        Myofilament(RDQ18(1)).advance(1e-3, 1.0, 1.0, 0.0)
    m = Myofilament(RDQ18(1), SL_ref=2.0)
    m.advance(1e-3, 1.0, 1.05, 0.0)
    assert np.all(m.stiffness_per_stretch() == 0.0)  # RDQ18's Ka is identically zero


def test_myofilament_satisfies_the_protocol():
    assert isinstance(Myofilament(Land2017(2)), ActivationModel)


def _twitch(model, dt=1e-3, n=600, SL=2.1):
    out = []
    for ca in calcium_trace(np.arange(n) * dt):
        model.advance_step(
            dt,
            np.full(model.num_cells, ca),
            np.full(model.num_cells, SL),
            np.zeros(model.num_cells),
        )
        out.append(model.get_active_tension().copy())
    return np.array(out)


def test_factors_of_one_leave_the_model_unchanged():
    np.testing.assert_array_equal(_twitch(Myofilament(Land2017(1))), _twitch(Land2017(1)))


def test_force_scale_scales_tension_and_stiffness():
    raw, m = Land2017(1), Myofilament(Land2017(1), force_scale=2.5)
    _twitch(raw), _twitch(m)
    np.testing.assert_allclose(m.get_active_tension(), 2.5 * raw.get_active_tension(), rtol=1e-14)
    np.testing.assert_allclose(
        m.get_active_stiffness(), 2.5 * raw.get_active_stiffness(), rtol=1e-14
    )


def test_rate_scale_is_a_longer_step_at_a_slower_velocity():
    raw, m = Musgrave2025(1), Myofilament(Musgrave2025(1), rate_scale=2.0)
    for i in range(200):
        SL = 2.2 - 1e-3 * i
        raw.advance_step(2e-3, 1.0, SL, -0.5)  # twice the step, half the velocity [µm/s]
        m.advance_step(1e-3, 1.0, SL, -1.0)
    np.testing.assert_allclose(m.get_active_tension(), raw.get_active_tension(), rtol=1e-12)


def test_ca_scale_is_the_model_seeing_scaled_calcium():
    raw, m = Land2017(1), Myofilament(Land2017(1), ca_scale=0.5)
    for _ in range(500):
        raw.advance_step(1e-3, 1.0, 2.0, 0.0)
        m.advance_step(1e-3, 2.0, 2.0, 0.0)
    np.testing.assert_allclose(m.get_active_tension(), raw.get_active_tension(), rtol=1e-14)


def test_buffer_reports_its_own_binding_rate_on_unscaled_calcium():
    buf = Land2017(1)
    m = Myofilament(Musgrave2025(1), ca_scale=3.0, buffer=buf)
    ref = Land2017(1)
    for ca in calcium_trace(np.arange(300) * 1e-3):
        m.advance_step(1e-3, ca, 2.0, 0.0)
        ref.advance_step(1e-3, ca, 2.0, 0.0)
    np.testing.assert_array_equal(m.get_calcium_binding_rate(), ref.get_calcium_binding_rate())
    np.testing.assert_array_equal(m.bound_calcium_fraction(), ref.bound_calcium_fraction())


def test_state_round_trip():
    m = Myofilament(Musgrave2025(1), buffer=Land2017(1))
    _twitch(m, n=200)
    state = m.get_state()
    a = _twitch(m, n=100)
    m.set_state(state)
    np.testing.assert_array_equal(_twitch(m, n=100), a)


def test_stretch_interface():
    m, ref = Myofilament(Land2017(1), SL_ref=1.9), Land2017(1)
    for _ in range(300):
        m.advance(1e-3, 2.0, 1.1, 0.0)
        ref.advance_step(1e-3, 2.0, 1.9 * 1.1, 0.0)
    np.testing.assert_allclose(m.get_active_tension(), ref.get_active_tension(), rtol=1e-14)
    # Land2017's SL0 is 1.8: per unit stretch of 1.9 um is 1.9/1.8 times per unit SL/SL0
    np.testing.assert_allclose(
        m.stiffness_per_stretch(), ref.get_active_stiffness() * 1.9 / 1.8, rtol=1e-14
    )


def test_atp_rate_is_nan_without_one():
    assert np.isnan(Myofilament(Land2017(2)).get_atp_hydrolysis_rate()).all()
    assert np.isfinite(Myofilament(Musgrave2025(2)).get_atp_hydrolysis_rate()).all()
