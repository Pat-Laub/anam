import functools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

from actuarialnam import ANAM, ANAMModule, SparsityConfig, api, sparsity
from actuarialnam.lattice import Lattice, Lattice1D, dykstra_projection
from actuarialnam.losses import poisson_nll
from actuarialnam.optimizer import (
    TrainingConfig,
    compute_smoothness_penalties,
    train_anam,
)
from actuarialnam.utils import plot_interaction_heatmap


def nam(**kwargs):
    return ANAM(**{"features": "all", "interactions": [], **kwargs})


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 400
    return pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "c": rng.choice(["a", "b", "c"], n),
            "expo": rng.uniform(0.1, 1.0, n),
            "y": rng.poisson(0.5, n).astype(float),
        }
    )


class TestInitBias:
    @pytest.mark.parametrize("distribution, shift", [("gamma", 0), ("gaussian", -900)])
    def test_starts_at_mean(self, distribution, shift):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"x": rng.normal(size=500)})
        y = pd.Series(rng.gamma(2, 200, 500) + shift)
        model = nam(distribution=distribution).fit(
            X, y, epochs=1, validation_split=0, verbose=False
        )
        target = np.log(y.mean()) if distribution == "gamma" else y.mean()
        assert model.module_.bias.item() == pytest.approx(target, abs=0.05)

    def test_uses_exposure(self, df):
        model = nam(exposure="expo").fit(
            df[["x", "expo"]], df["y"], epochs=1, validation_split=0, verbose=False
        )
        target = np.log(df["y"].sum() / df["expo"].sum())
        assert model.module_.bias.item() == pytest.approx(target, abs=0.05)

    def test_can_be_disabled(self, df):
        model = nam(init_bias=False).fit(
            df[["x"]], df["y"], epochs=1, validation_split=0, verbose=False
        )
        assert model.module_.bias.item() == pytest.approx(0.0, abs=0.05)

    def test_screening_starts_at_mean(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"x": rng.normal(size=500), "z": rng.normal(size=500)})
        y = pd.Series(rng.gamma(2, 200, 500))
        model = ANAM("gamma").rank_interactions(
            X, y, n_main=2, ensemble_size=1, ensemble_epochs=1,
            random_state=0, verbose=False,
        )
        assert model.baseline_val_loss_ < 10


def test_screening_uses_identity_link():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=1000), "z": rng.normal(size=1000)})
    y = (X["x"] - 5).rename("y")
    model = ANAM("gaussian").rank_interactions(
        X, y, n_main=2, ensemble_size=1, ensemble_epochs=200,
        random_state=0, verbose=False,
    )
    assert model.main_importance_["x"] == pytest.approx(1, abs=0.2)
    assert model.baseline_val_loss_ < 0.1
    assert max(model._interaction_losses_.values()) < 0.1


class TestUnseenCategory:
    def test_has_zero_effect(self, df):
        model = nam(interactions=[("x", "c")]).fit(
            df[["x", "c"]], df["y"], epochs=30, random_state=0, verbose=False
        )
        unseen = pd.DataFrame({"x": [0.5, -1.0], "c": ["new", "new"]})
        components = model.predict_components(unseen)
        assert (components["c"] == 0).all()
        assert (components["x_c"] == 0).all()
        seen = model.predict_components(unseen.assign(c="a"))
        assert (seen["c"] != 0).all() and (seen["x_c"] != 0).all()


class TestRefit:
    @pytest.mark.parametrize("chosen", [False, True])
    def test_refit_matches_fresh_fit(self, df, chosen):
        X, y = df[["x", "z"]], df["y"]
        kwargs = dict(epochs=3, random_state=0, verbose=False)

        def make(X):
            model = ANAM() if chosen else nam()
            if chosen:
                model.rank_main_effects(
                    X, y, ensemble_size=1, ensemble_epochs=1, random_state=0,
                    verbose=False,
                )
                model.choose(n_main=2, n_interactions=0)
            return model

        refit = make(X).fit(X, y, **kwargs).fit(X + 100, y, **kwargs)
        fresh = make(X + 100).fit(X + 100, y, **kwargs)
        np.testing.assert_allclose(
            refit.predict(X + 100), fresh.predict(X + 100), rtol=1e-3
        )

    def test_auto_selection_reruns(self, monkeypatch):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(1000, 3)), columns=["x0", "x1", "x2"])
        monkeypatch.setattr(
            "actuarialnam.api.SparsityConfig",
            lambda **k: SparsityConfig(
                **{**k, "num_ensemble": 1, "ensemble_epochs": 100, "batch_size": 100}
            ),
        )
        model = ANAM(interactions=[])
        for name in ["x0", "x2"]:
            y = pd.Series(rng.poisson(np.exp(X[name])))
            model.fit(X, y, epochs=2, random_state=0, verbose=False)
            assert model.main_importance_.index[0] == name


    def test_rank_after_fit_without_categorical(self, df):
        X, y = df[["x", "z", "c"]], df["y"]
        kwargs = dict(ensemble_size=1, ensemble_epochs=1, random_state=0, verbose=False)
        model = ANAM().rank_main_effects(X, y, **kwargs)
        model.choose(n_main=2, n_interactions=0)
        assert set(model.features_) == {"x", "z"}
        model.fit(X, y, epochs=1, random_state=0, verbose=False)
        before = model.predict(X)

        model.rank_interactions(X, y, n_main=3, **kwargs)
        pairs = {frozenset(p) for p in model._interaction_losses_}
        assert pairs == {frozenset("xz"), frozenset("xc"), frozenset("zc")}
        np.testing.assert_array_equal(model.predict(X), before)


class TestConfigErrors:
    @pytest.mark.parametrize(
        "monotone", [{"typo": "increasing"}, {"x": "decreasng"}, {"c": "increasing"}]
    )
    def test_bad_monotone(self, df, monotone):
        with pytest.raises(ValueError, match="monotone"):
            nam(monotone=monotone).fit(df[["x", "c"]], df["y"], epochs=1, verbose=False)

    def test_bad_monotone_when_ranking(self, df):
        with pytest.raises(ValueError, match="monotone"):
            ANAM(monotone={"typo": "increasing"}).rank_main_effects(
                df[["x", "z"]], df["y"], ensemble_size=1, ensemble_epochs=1,
                verbose=False,
            )

    def test_missing_exposure_in_fit(self, df):
        with pytest.raises(ValueError, match="expoo"):
            nam(exposure="expoo").fit(
                df[["x", "expo"]], df["y"], epochs=1, verbose=False
            )

    def test_missing_exposure_in_predict(self, df):
        model = nam(exposure="expo").fit(
            df[["x", "expo"]], df["y"], epochs=1, verbose=False
        )
        with pytest.raises(ValueError, match="expo"):
            model.predict(df[["x"]])


class TestMonotoneCategoricalInteraction:
    def test_explicit_pair_raises(self, df):
        model = nam(interactions=[("x", "c")], monotone={"x": "increasing"})
        with pytest.raises(NotImplementedError, match="x.*c"):
            model.fit(df[["x", "c"]], df["y"], epochs=1, verbose=False)

    def test_ranking_skips_pair(self, df):
        model = ANAM(monotone={"x": "increasing"}).rank_interactions(
            df[["x", "z", "c"]], df["y"], n_main=3, ensemble_size=1,
            ensemble_epochs=1, random_state=0, verbose=False,
        )
        pairs = {frozenset(p) for p in model._interaction_losses_}
        assert pairs == {frozenset("xz"), frozenset("zc")}


class TestSmoothnessCentering:
    @pytest.mark.parametrize("monotone", [None, {"x": "increasing"}])
    def test_penalty_leaves_running_mean_alone(self, df, monotone):
        model = nam(monotone=monotone).fit(
            df[["x"]], df["y"], epochs=1, verbose=False
        )
        center = model.module_.main_subnets["x"].output_center
        before = center.running_mean.clone()

        model.module_.train()
        penalty = compute_smoothness_penalties(
            model.module_, ["x"], {"x": model.feature_configs_["x"]["bounds"]}, 1.0
        )
        penalty.backward()

        assert torch.equal(center.running_mean, before)
        assert center.training
        assert any(p.grad is not None for p in model.module_.parameters())


def test_categorical_effects_start_at_zero(df):
    model = nam().fit(
        df[["c"]], df["y"], epochs=1, lr=0.01, random_state=0, verbose=False
    )
    _, values = model.effect("c")
    assert np.abs(values).max() < 0.05


def test_monotone_effect_never_reverses():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=2000)})
    y = pd.Series(rng.poisson(np.exp(-X["x"])))
    model = nam(monotone={"x": "increasing"}).fit(
        X, y, epochs=20, batch_size=200, lr=0.5, random_state=0, verbose=False
    )
    _, effect = model.effect("x")
    assert np.diff(effect).min() >= -1e-6


class TestOffset:
    @pytest.fixture
    def counts(self):
        rng = np.random.default_rng(0)
        offset = rng.normal(0, 1.5, 1000)
        X = pd.DataFrame({"x": rng.normal(size=1000), "expo": np.exp(offset)})
        y = pd.Series(rng.poisson(np.exp(0.5 * X["x"] + offset)).astype(float))
        return X, y, offset

    def test_stays_with_its_rows(self, counts):
        X, y, offset = counts
        kwargs = dict(epochs=5, random_state=0, verbose=False)
        by_offset = nam().fit(X[["x"]], y, offset=offset, **kwargs)
        by_column = nam(exposure="expo").fit(X, y, **kwargs)
        assert by_offset.history_["val_loss"] == pytest.approx(
            by_column.history_["val_loss"], rel=1e-4
        )

    def test_reaches_the_screening(self, counts, monkeypatch):
        X, y, offset = counts
        seen = {}

        def fake_ensemble(feature_configs, *args, **kwargs):
            seen.update(kwargs)
            return [dict.fromkeys(feature_configs, 1.0)]

        monkeypatch.setattr(sparsity, "train_ensemble_main_effects", fake_ensemble)
        ANAM(interactions=[]).fit(
            X[["x"]], y, offset=offset, epochs=1, random_state=0, verbose=False
        )
        assert len(seen["train_offset"]) == 800
        assert len(seen["val_offset"]) == 200

    def test_needs_validation_offset(self, counts):
        X, y, offset = counts
        with pytest.raises(ValueError, match="offset_val"):
            nam().fit(X[["x"]], y, X_val=X[["x"]], y_val=y, offset=offset, epochs=1)


def test_decreasing_mirrors_increasing():
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, 1000)
    y = pd.Series(rng.poisson(np.exp(0.8 * x)).astype(float))
    up, down = (
        nam(monotone={"x": direction})
        .fit(
            pd.DataFrame({"x": sign * x}), y,
            epochs=100, validation_split=0, random_state=0, verbose=False,
        )
        .effect("x")[1]
        for sign, direction in [(1, "increasing"), (-1, "decreasing")]
    )
    np.testing.assert_allclose(down[::-1], up, atol=0.05)


@pytest.mark.parametrize("batch_size", [5000, 399])
def test_effects_have_mean_zero(df, batch_size):
    X = df[["x", "z", "c", "expo"]]
    model = nam(exposure="expo", interactions=[("x", "z")], monotone={"z": "increasing"})
    model.fit(
        X, df["y"], epochs=10, batch_size=batch_size, validation_split=0,
        random_state=0, verbose=False,
    )
    means = model.predict_components(X)[["x", "z", "c", "x_z"]].mean()
    np.testing.assert_allclose(means, 0, atol=1e-5)


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_training_on_a_gpu_leaves_the_model_on_the_cpu(df, monkeypatch):
    train = functools.partial(train_anam, device=torch.accelerator.current_accelerator())
    monkeypatch.setattr(api, "train_anam", train)
    model = nam(interactions=[("x", "z")]).fit(
        df[["x", "z"]], df["y"], epochs=2, random_state=0, verbose=False
    )
    assert np.isfinite(model.predict(df)).all()
    assert np.isfinite(model.effect("x", "z")[2]).all()


def test_pair_of_categoricals(df):
    X = df[["x", "c"]].assign(d=np.where(df["z"] > 0, "u", "v"))
    model = nam(interactions=[("c", "d")]).fit(
        X, df["y"], epochs=2, random_state=0, verbose=False
    )
    assert np.isfinite(model.predict(X)).all()
    assert model.effect("c", "d")[2].shape == (3, 2)


class TestColumnNames:
    @pytest.mark.parametrize("name", ["veh.age", "type", 0])
    @pytest.mark.parametrize("monotone", [False, True])
    def test_any_name_works(self, df, name, monotone, tmp_path):
        X = df[["x", "z"]].set_axis([name, "z"], axis=1)
        model = nam(
            interactions=[(name, "z")],
            monotone={name: "increasing"} if monotone else None,
            smoothness=1e-3,
        ).fit(X, df["y"], epochs=2, random_state=0, verbose=False)
        model.plot_importance()
        model.save(tmp_path / "model.pt")
        loaded = ANAM.load(tmp_path / "model.pt")
        np.testing.assert_array_equal(loaded.predict(X), model.predict(X))

    def test_screening_any_name(self, df):
        X = df[["x", "z"]].set_axis(["veh.age", 0], axis=1)
        model = ANAM().rank_interactions(
            X, df["y"], ensemble_size=1, ensemble_epochs=2, random_state=0, verbose=False
        )
        assert len(model._interaction_losses_) == 1

    @pytest.mark.parametrize(
        "names, pairs",
        [
            (["veh", "age", "veh_age"], [("veh", "age")]),
            (["a", "b_c", "a_b", "c"], [("a", "b_c"), ("a_b", "c")]),
        ],
    )
    def test_ambiguous_names_raise(self, names, pairs):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(50, len(names))), columns=names)
        with pytest.raises(ValueError, match="same name"):
            nam(interactions=pairs).fit(X, pd.Series(np.ones(50)), epochs=1, verbose=False)


@pytest.mark.parametrize("monotone", [None, {"k": "increasing"}])
def test_smoothing_a_constant_column(df, monotone):
    X = df[["x"]].assign(k=5.0)
    model = nam(smoothness=1e-3, monotone=monotone).fit(
        X, df["y"], epochs=2, random_state=0, verbose=False
    )
    assert np.isfinite(model.predict(X)).all()


class TestRanking:
    kwargs = dict(ensemble_size=1, ensemble_epochs=30, random_state=0, verbose=False)

    def test_leaves_the_fitted_model_alone(self, df, tmp_path):
        model = nam(features=["x", "c"]).fit(
            df, df["y"], epochs=2, random_state=0, verbose=False
        )
        model.save(tmp_path / "model.pt")
        model = ANAM.load(tmp_path / "model.pt")
        before = model.predict(df[["x", "c"]])
        model.rank_main_effects(df[["x", "z", "c"]], df["y"], **self.kwargs)
        np.testing.assert_array_equal(model.predict(df[["x", "c"]]), before)

    def test_notices_new_data(self, df):
        X = df[["x", "z"]]
        rng = np.random.default_rng(0)
        y1, y2 = (pd.Series(rng.poisson(np.exp(X[c])).astype(float)) for c in X)
        model = ANAM().rank_main_effects(X, y1, **self.kwargs)
        model.rank_main_effects(X, y2, **self.kwargs)
        fresh = ANAM().rank_main_effects(X, y2, **self.kwargs)
        pd.testing.assert_series_equal(model.main_importance_, fresh.main_importance_)


@pytest.mark.parametrize(
    "scores, kept",
    [
        ([10.0, 9.9, 9.8, 0.0], 3),
        ([10.0, 9.8, 9.5, 9.0, 0.1, 0.0], 4),
        ([10.0, 9.0, 0.3, 0.2, 0.1, 0.0], 2),
    ],
)
def test_elbow_keeps_the_whole_plateau(scores, kept):
    assert sparsity._find_elbow(scores) == kept


def test_heatmap_of_a_reversed_pair():
    bounds = (-1.0, 1.0)
    config = {"type": "continuous", "bounds": bounds}
    module = ANAMModule({"a": config, "b": config}, interactions=[("a", "b")]).eval()
    surfaces = []
    for pair in [("a", "b"), ("b", "a")]:
        ax = plt.figure().add_subplot()
        contourf = ax.contourf
        ax.contourf = lambda x, y, z, **kw: surfaces.append(z) or contourf(x, y, z, **kw)
        plot_interaction_heatmap(module, *pair, bounds, bounds, ax=ax)
    np.testing.assert_allclose(surfaces[1], surfaces[0].T, atol=1e-6)


def test_lattice_at_its_upper_end():
    line = Lattice1D(40, "increasing")
    line.lattice_params.data = torch.arange(40.0)
    assert line(torch.tensor([39.0])).item() == 39
    surface = Lattice(40, 40, "increasing", "increasing")
    surface.lattice_params.data = (torch.arange(40.0)[:, None] + torch.arange(40.0)).ravel()
    assert surface([torch.tensor([39.0]), torch.tensor([39.0])]).item() == 78


def test_projection_is_exactly_monotone():
    params = 10 * torch.randn(36, generator=torch.Generator().manual_seed(0))
    projected = dykstra_projection(params, 6, 6, "increasing", "decreasing", max_iter=5)
    steps = projected.view(6, 6)
    assert (steps.diff(dim=0) >= 0).all()
    assert (steps.diff(dim=1) <= 0).all()


def test_auto_features_include_those_of_a_listed_pair(df, monkeypatch):
    monkeypatch.setattr(
        sparsity,
        "train_ensemble_main_effects",
        lambda *args, **kwargs: [{"x": 1.0, "z": 0.01, "c": 0.0}],
    )
    model = ANAM(interactions=[("x", "z")]).fit(
        df[["x", "z", "c"]], df["y"], epochs=1, random_state=0, verbose=False
    )
    assert model.features_ == ["x", "z"]


def test_auto_interactions_pair_the_listed_features():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 5)), columns=list("abcde"))
    y = pd.Series(rng.poisson(np.exp(X["c"] + X["d"])).astype(float))
    X["unused"] = np.nan
    model = ANAM(features=["a", "b"]).rank_interactions(
        X, y, ensemble_size=1, ensemble_epochs=20, random_state=0, verbose=False
    )
    assert list(model._interaction_losses_) == [("a", "b")]
    model.choose()
    assert set(model.features_) == {"a", "b"}


class TestNonFiniteLoss:
    def test_missing_value(self, df):
        X = df[["x", "z"]].copy()
        X.loc[3, "x"] = np.nan
        with pytest.raises(ValueError, match="not finite"):
            nam().fit(X, df["y"], epochs=2, random_state=0, verbose=False)

    @pytest.mark.parametrize("where", ["training", "validation"])
    def test_zero_claim_under_gamma(self, df, where):
        X, positive = df[["x"]], df["y"] + 1
        zero = positive.where(positive.index > 0, 0)
        y, y_val = (zero, positive) if where == "training" else (positive, zero)
        with pytest.raises(ValueError, match="not finite"):
            nam(distribution="gamma").fit(
                X, y, X_val=X, y_val=y_val, epochs=2, random_state=0, verbose=False
            )


def test_one_dimensional_targets():
    rng = torch.Generator().manual_seed(0)
    x = {"x": torch.randn(200, generator=rng)}
    y = torch.poisson(torch.exp(x["x"]), generator=rng)
    histories = []
    for target in [y, y[:, None]]:
        torch.manual_seed(0)
        module = ANAMModule({"x": {"type": "continuous", "bounds": (-3.0, 3.0)}})
        config = TrainingConfig(epochs=3, verbose=False)
        histories.append(train_anam(module, x, target, x, target, config=config, loss_fn=poisson_nll))
    assert histories[0] == histories[1]


def test_choosing_again_leaves_the_fitted_model_usable(df, tmp_path):
    X = df[["x", "z"]]
    model = nam(interactions=[("x", "z")]).fit(
        X, df["y"], epochs=1, random_state=0, verbose=False
    )
    model.rank_main_effects(
        X, df["y"], ensemble_size=1, ensemble_epochs=1, random_state=0, verbose=False
    )
    model.choose(n_main=1, n_interactions=0)
    model.save(tmp_path / "model.pt")
    np.testing.assert_array_equal(ANAM.load(tmp_path / "model.pt").predict(X), model.predict(X))
    assert any("Interaction" in ax.get_title() for ax in model.plot_effects().axes)


def test_interaction_with_unordered_levels():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=3000), "c": rng.choice(list("abcdefghijklmnopqrst"), 3000)})
    slopes = dict(zip("abcdefghijklmnopqrst", rng.permutation([-1.0, 1.0] * 10)))
    y = X["x"] * X["c"].map(slopes)
    model = nam(distribution="gaussian", interactions=[("x", "c")]).fit(
        X, y, X_val=X, y_val=y, epochs=30, batch_size=256, random_state=0, verbose=False
    )
    assert np.mean((model.predict(X) - y) ** 2) < 0.1 * y.var()
