"""`set_metabolites`: metabolites that change during a run, also one value per cell."""

import numpy as np
import pytest

import crossbridge
from crossbridge import Land2017, Marzban2020, Musgrave2025, Tewari2016, Tran2010
from crossbridge.base import CardiacActivationModel
from crossbridge.myofilament import Myofilament

SENSITIVE = [Musgrave2025, Tewari2016, Marzban2020, Tran2010]
#: metabolites far from each model's defaults, as in ischemia
ISCHEMIC = {"MgATP": 2.0, "MgADP": 0.3, "Pi": 20.0, "pH": 6.5}
DT = 1e-3  # [s] per call


def metabolites(cls: type[CardiacActivationModel], values: dict) -> dict:
    return {k: v for k, v in values.items() if k in cls.METABOLITES}


def protocol(n: int, steps: int = 300) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Calls of 1 ms: a calcium pulse; from 100 ms a fast shortening for 10 ms and then a slow
    one, each cell at its own speed, cell 0 fastest, so that its strain sub-steps (Rice2008,
    Tran2010) and its free heads (Musgrave2025) differ from its batch-mates'."""
    fast, slow = np.linspace(-30.0, -1.0, n), np.linspace(-1.5, -0.1, n)  # [um/s]
    out, SL = [], np.full(n, 2.2)
    for k in range(steps):
        t = k * DT
        Ca = np.full(n, 0.1 + 1.5 * np.exp(-(((t - 0.08) / 0.04) ** 2)))
        dSL = fast if 0.1 <= t < 0.11 else slow if 0.11 <= t < 0.25 else np.zeros(n)
        SL = SL + dSL * DT
        out.append((Ca, SL.copy(), dSL))
    return out


def run(model: CardiacActivationModel, calls) -> np.ndarray:
    ta = []
    for Ca, SL, dSL in calls:
        model.advance_step(DT, Ca, SL, dSL)
        ta.append(model.get_active_tension().copy())
    return np.array(ta)


@pytest.mark.parametrize("cls", SENSITIVE)
def test_every_metabolite_sensitive_model_lists_its_metabolites(cls):
    assert set(cls.METABOLITES) <= {"MgATP", "MgADP", "Pi", "pH"} and cls.METABOLITES
    assert set(cls.METABOLITES) <= set(cls.default_parameters())


def test_models_without_metabolites_refuse_them():
    model = Land2017(2)
    model.set_metabolites()  # nothing to set
    with pytest.raises(ValueError, match="Land2017 has no metabolite 'Pi'"):
        model.set_metabolites(Pi=1.0)


@pytest.mark.parametrize("cls", SENSITIVE)
def test_setting_metabolites_is_building_the_model_with_them(cls):
    values = metabolites(cls, ISCHEMIC)
    built = cls(3, params={**cls.default_parameters(), **values})
    set_ = cls(3)
    set_.set_metabolites(**values)
    set_.reset()  # a model whose rest depends on its metabolites (Tran2010) starts from the new one
    assert set_.p == built.p
    calls = protocol(3, steps=120)
    assert np.array_equal(run(set_, calls), run(built, calls))


@pytest.mark.parametrize("cls", SENSITIVE)
def test_a_change_during_a_run_takes_effect_from_the_next_step(cls):
    calls = protocol(2, steps=150)
    a, b = cls(2), cls(2)
    run(a, calls[:80])
    run(b, calls[:80])
    b.set_metabolites(**metabolites(cls, ISCHEMIC))
    assert np.array_equal(a.get_active_tension(), b.get_active_tension())  # the state is untouched
    ta_a, ta_b = run(a, calls[80:]), run(b, calls[80:])
    assert np.all(ta_b.max(axis=0) < ta_a.max(axis=0))


@pytest.mark.parametrize("cls", SENSITIVE)
def test_one_value_per_cell_is_each_cell_on_its_own(cls, monkeypatch):
    """Cells with different metabolites in one model agree with one model per cell, also on the
    paths where a model steps some cells alone (Musgrave2025's free heads coming off their clamp,
    Rice2008's per-cell strain sub-steps)."""
    n = 3
    per_cell = {
        k: np.linspace(v, cls.default_parameters()[k], n)
        for k, v in metabolites(cls, ISCHEMIC).items()
    }
    subsets = []
    original = CardiacActivationModel._cells

    def counting(self, i):
        subsets.append(np.size(i))
        return original(self, i)

    monkeypatch.setattr(CardiacActivationModel, "_cells", counting)
    together = cls(n)
    together.set_metabolites(**per_cell)
    together.reset()
    calls = protocol(n)
    ta = run(together, calls)
    for c in range(n):
        alone = cls(1)
        alone.set_metabolites(**{k: float(v[c]) for k, v in per_cell.items()})
        alone.reset()
        ta_c = run(alone, [(Ca[c : c + 1], SL[c : c + 1], dSL[c : c + 1]) for Ca, SL, dSL in calls])
        np.testing.assert_allclose(ta[:, c], ta_c[:, 0], rtol=1e-10, atol=1e-12)
    if cls in (Musgrave2025, Tran2010):
        assert subsets, "the protocol did not reach the path that steps some cells alone"


@pytest.mark.parametrize("cls", SENSITIVE)
def test_wrong_shapes_and_values_are_refused(cls):
    model = cls(3)
    name = cls.METABOLITES[0]
    with pytest.raises(ValueError, match="one value per cell"):
        model.set_metabolites(**{name: np.ones(2)})
    with pytest.raises(ValueError, match="finite"):
        model.set_metabolites(**{name: np.nan})
    before = dict(model.p)
    with pytest.raises(ValueError):
        model.set_metabolites(**{name: 1.0, "nope": 1.0})
    assert model.p == before  # nothing set when anything is refused


def test_myofilament_passes_metabolites_to_its_model():
    m = Myofilament(Musgrave2025(2), ca_scale=2.0)
    m.set_metabolites(Pi=np.array([1.0, 10.0]))
    assert np.array_equal(m.model.p["Pi"], [1.0, 10.0])


def test_every_registry_model_has_the_method():
    for cls in crossbridge.MODEL_REGISTRY.values():
        assert callable(getattr(cls, "set_metabolites", None))
        assert isinstance(cls.METABOLITES, tuple)
