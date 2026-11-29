"""What every model refuses: a `params` key that is not one of its parameters, and a
calcium, sarcomere length or velocity that is not finite. Both used to pass without a
word -- a misspelled key ran with the default, a NaN turned the state into NaN -- so a
coupled simulation could carry on with a wrong or broken model."""

import numpy as np
import pytest

from crossbridge import MODEL_REGISTRY, Land2017, Musgrave2025, Rice2008

MODELS = sorted(MODEL_REGISTRY)


@pytest.mark.parametrize("name", MODELS)
def test_unknown_parameter_raises(name):
    cls = MODEL_REGISTRY[name]
    with pytest.raises(ValueError, match="not_a_parameter"):
        cls(1, params={"not_a_parameter": 1.0})


@pytest.mark.parametrize("name", MODELS)
def test_known_parameters_are_accepted(name):
    cls = MODEL_REGISTRY[name]
    model = cls(1, params=cls.default_parameters())
    assert model.p == cls.default_parameters()


def test_unknown_parameter_suggests_the_close_one():
    with pytest.raises(ValueError, match="did you mean Tref"):
        Land2017(1, params={"Tref_": 1.0})


@pytest.mark.parametrize(
    "cls, parameter_set",
    [
        (Musgrave2025, "diabetic_parameters"),
        (Rice2008, "rabbit_parameters"),
        (Land2017, "whole_organ_parameters"),
        (Land2017, "torord_land_parameters"),
    ],
)
def test_parameter_sets_are_valid_params(cls, parameter_set):
    params = getattr(cls, parameter_set)()
    assert cls(1, params=params).p == params


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize(
    "inputs",
    [
        (np.nan, 2.2, None),
        (1.0, np.inf, None),
        (np.array([1.0, np.nan]), 2.2, None),
        (1.0, np.array([2.2, -np.inf]), None),
        (1.0, 2.2, np.nan),
    ],
    ids=["Ca", "SL", "Ca-cell", "SL-cell", "dSL"],
)
def test_non_finite_input_raises_before_the_state_changes(name, inputs):
    model = MODEL_REGISTRY[name](2)
    model.advance_step(1e-3, 1.0, 2.2)
    before = model.get_state()
    Ca, SL, dSL = inputs
    if name == "RDQ18" and dSL is not None:  # RDQ18 ignores dSL
        model.advance_step(1e-3, Ca, SL, dSL)
        return
    with pytest.raises(ValueError, match="not finite"):
        model.advance_step(1e-3, Ca, SL, dSL)
    after = model.get_state()
    for key, value in before.items():
        np.testing.assert_array_equal(np.asarray(after[key]), np.asarray(value), err_msg=key)


def test_land2017_parameter_sets():
    """Table B's whole-organ column, and Margara et al. (2021)'s recalibration of it."""
    defaults = Land2017.default_parameters()
    whole = Land2017.whole_organ_parameters()
    changed = {k: v for k, v in whole.items() if defaults[k] != v}
    assert changed == {
        "ca50_ref": 0.805,
        "nTm": 5.0,
        "kuw": 182.0,
        "kws": 12.0,
        "Tref": 120000.0,
    }
    torord = Land2017.torord_land_parameters()
    assert {k: v for k, v in torord.items() if whole[k] != v} == {"nTm": 2.4, "ku": 40.0}


def test_land2017_intact_sets_contract_on_an_intact_transient():
    """The reason the sets exist: with a sub-micromolar transient the skinned defaults
    barely contract, the intact sets do."""
    from crossbridge import calcium_trace

    t = np.arange(0.0, 1.0, 1e-3)
    calcium = calcium_trace(t, cmax=0.5, c0=0.08)
    peaks = {}
    for name, params in [
        ("defaults", None),
        ("whole_organ", Land2017.whole_organ_parameters()),
        ("torord_land", Land2017.torord_land_parameters()),
    ]:
        model = Land2017(1, params=params)
        for _ in range(1000):  # past the start-up transient of the slow ku
            model.advance_step(1e-3, 0.08, 1.8)
        Ta = []
        for ca in calcium:
            model.advance_step(1e-3, ca, 1.8)
            Ta.append(model.get_active_tension()[0])
        peaks[name] = max(Ta)
    assert peaks["defaults"] < 0.1
    assert peaks["whole_organ"] > 1.0
    assert peaks["torord_land"] > 1.0
