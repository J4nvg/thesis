"""``+tiers.mode=weekly`` through the real run stage, on a synthetic panel.

Same toy set-up as ``test_pipeline_stages.py`` (4 regions, 121 days, darts'
``LinearRegressionModel``, seconds to run). The tier oracle is replaced by one
over hand-made strike days whose tiers change during the backtest, so the
Activity paradigm has to regroup and the Global static has to move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("darts")

from strikecast.backtest import grouping  # noqa: E402
from strikecast.config.schema import (  # noqa: E402
    DataConfig,
    ExperimentConfig,
    ModelEntry,
    ParadigmConfig,
    SeedConfig,
    SeriesConfig,
    StageConfig,
    StoreConfig,
    TiersConfig,
    TrackingConfig,
    TransformConfig,
)
from strikecast.data.series import build_bundle  # noqa: E402
from strikecast.data.tiers import TierOracle  # noqa: E402
from strikecast.pipeline import run_stage, tier_context  # noqa: E402
from strikecast.pipeline.data_stage import DataArtifacts, FeatureSets  # noqa: E402
from strikecast.store import RunStore  # noqa: E402

N_STEPS = 121
REGIONS = ("alpha", "beta", "gamma", "delta")
ACTIVITY = {"alpha": 1, "beta": 1, "gamma": 2, "delta": 3}
PAST, FUTURE = ["past_a"], ["holiday_x"]
DATES = pd.date_range("2023-01-01", periods=N_STEPS, freq="D")


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frames = [
        pd.DataFrame(
            {
                "region": region,
                "event_date": DATES,
                "Activity_Level": ACTIVITY[region],
                "y": rng.poisson(1.0 + i, N_STEPS).astype(float),
                "past_a": rng.normal(size=N_STEPS),
                "holiday_x": (DATES.dayofweek >= 5).astype(float),
            }
        )
        for i, region in enumerate(REGIONS)
    ]
    return pd.concat(frames, ignore_index=True)


def _strike_days() -> pd.DataFrame:
    """alpha is quiet until day 80, then strikes daily: it changes group in the test period."""
    t = np.arange(N_STEPS)
    return pd.DataFrame(
        {
            "alpha": (t >= 80).astype(int),
            "beta": (t % 10 == 0).astype(int),
            "gamma": (t % 3 == 0).astype(int),
            "delta": (t % 10 != 0).astype(int),
        },
        index=DATES,
    )


@pytest.fixture
def data() -> DataArtifacts:
    bundle = build_bundle(_panel(), "y", PAST, FUTURE, SeriesConfig(), ACTIVITY)
    return DataArtifacts(
        bundle=bundle,
        features=FeatureSets(list(PAST), list(FUTURE), "test", "feathash"),
        panel_hash="panelhash",
        series_hash="serieshash",
        activity_by_region=dict(ACTIVITY),
    )


def _cfg(tmp_path, tiers: TiersConfig | None) -> ExperimentConfig:
    return ExperimentConfig(
        name="diff",
        data=DataConfig(target="y"),
        series=SeriesConfig(),
        transform=TransformConfig(kind="diff"),
        models=[ModelEntry(name="linear")],
        paradigms=[ParadigmConfig(name=p) for p in ("global", "activity", "local")],
        stages={
            "cv": StageConfig(start="cv_start_frac"),
            "test": StageConfig(start="train_val_end"),
        },
        seeds=SeedConfig(tuning_seed=42, eval_seeds=[42]),
        tracking=TrackingConfig(backend="noop"),
        store=StoreConfig(root=str(tmp_path / "runs")),
        tiers=tiers,
    )


@pytest.fixture
def toy_oracle(monkeypatch):
    oracle = TierOracle(_strike_days())
    monkeypatch.setattr(tier_context, "_oracle", lambda *args: oracle)
    return oracle


def _preds(cfg, data, paradigm):
    store = RunStore(cfg.store.root)
    run_stage.run_stage(cfg, "linear", paradigm, 42, "test", data, store=store)
    key = run_stage.RunKey(cfg.name, "linear", paradigm, 42)
    return store.load_predictions(key, "test", legacy_order=True).frame


def test_the_toy_tiers_change_during_the_test_period(toy_oracle) -> None:
    first, last = toy_oracle.at(DATES[96]), toy_oracle.at(DATES[110])
    assert first != last


def test_activity_paradigm_regroups_at_every_refit(tmp_path, data, toy_oracle, monkeypatch):
    seen: list[dict[str, list[int]]] = []
    original = grouping.TierRegroupingForecaster.fit

    def spy(self, train_series, *, cutoff):
        original(self, train_series, cutoff=cutoff)
        seen.append(self.history[-1][1])

    monkeypatch.setattr(grouping.TierRegroupingForecaster, "fit", spy)
    weekly = _preds(_cfg(tmp_path / "w", TiersConfig()), data, "activity")
    static = _preds(_cfg(tmp_path / "s", None), data, "activity")

    assert len(seen) == 3  # one regrouping per refit of the test stage
    assert len({repr(sorted(g.items())) for g in seen}) > 1  # the groups moved
    # same rows as the static run, every region and fold filled
    cols = ["region", "fold", "horizon", "date"]
    assert weekly[cols].reset_index(drop=True).equals(static[cols].reset_index(drop=True))
    assert weekly["y_pred"].notna().all()


def test_global_paradigm_moves_the_static_and_nothing_else(tmp_path, data, toy_oracle):
    weekly = _preds(_cfg(tmp_path / "w", TiersConfig()), data, "global")
    static = _preds(_cfg(tmp_path / "s", None), data, "global")
    cols = ["region", "fold", "horizon", "date", "y_true"]
    assert weekly[cols].reset_index(drop=True).equals(static[cols].reset_index(drop=True))
    assert not np.allclose(weekly["y_pred"].to_numpy(), static["y_pred"].to_numpy())


def test_static_tiers_are_the_thesis_code_path(tmp_path, data, monkeypatch):
    def boom(*args):
        raise AssertionError("the oracle must not be built for static tiers")

    monkeypatch.setattr(tier_context, "_oracle", boom)
    frame = _preds(_cfg(tmp_path, None), data, "activity")
    assert frame["y_pred"].notna().all()
