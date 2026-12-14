"""Point-in-time activity tiers (``+tiers.mode=weekly``, peer review Dec 2026)."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest
from darts import TimeSeries

from strikecast.backtest.grouping import TierRegroupingForecaster
from strikecast.backtest.protocols import SINGLE_CHANNEL
from strikecast.data.tiers import (
    STATIC_COL,
    TierEncoding,
    TierOracle,
    TierStatics,
    kmeans_1d,
    restatic,
    strike_days,
    tiers_from_shares,
)


# --------------------------------------------------------------------------- #
# exact 1D k-means
# --------------------------------------------------------------------------- #
def _sse(x: np.ndarray, labels: np.ndarray) -> float:
    return float(sum(((x[labels == g] - x[labels == g].mean()) ** 2).sum() for g in set(labels)))


def _brute_force(x: np.ndarray, k: int) -> float:
    """Best SSE over every split of the sorted values into k contiguous groups."""
    xs = np.sort(x)
    best = np.inf
    for cuts in itertools.combinations(range(1, len(xs)), k - 1):
        bounds = [0, *cuts, len(xs)]
        sse = sum(
            ((xs[a:b] - xs[a:b].mean()) ** 2).sum() for a, b in itertools.pairwise(bounds)
        )
        best = min(best, sse)
    return float(best)


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("k", [2, 3, 4])
def test_kmeans_1d_is_optimal(seed: int, k: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.gamma(0.7, size=int(rng.integers(k, 11)))
    labels = kmeans_1d(x, k)
    assert sorted(set(labels)) == list(range(k))
    assert _sse(x, labels) == pytest.approx(_brute_force(x, k), abs=1e-12)


def test_kmeans_1d_labels_follow_the_centroids() -> None:
    x = np.array([5.0, 0.1, 9.0, 0.2, 5.5, 9.1])
    labels = kmeans_1d(x, 3)
    assert list(labels) == [1, 0, 2, 0, 1, 2]


def test_kmeans_1d_rejects_too_few_values() -> None:
    with pytest.raises(ValueError):
        kmeans_1d([1.0, 2.0], 3)


def test_transform_changes_the_split() -> None:
    # On the raw share the gap between busy regions dominates; arcsine-sqrt
    # evens out the noise and separates the quiet ones.
    shares = {"a": 0.005, "b": 0.03, "c": 0.06, "d": 0.4, "e": 0.47, "f": 0.5}
    raw = tiers_from_shares(shares, transform="none")
    asin = tiers_from_shares(shares, transform="asin")
    assert raw != asin
    assert asin == {"a": 1, "b": 2, "c": 2, "d": 3, "e": 3, "f": 3}


# --------------------------------------------------------------------------- #
# the oracle
# --------------------------------------------------------------------------- #
def _days(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rates = {"r1": 0.02, "r2": 0.05, "r3": 0.2, "r4": 0.25, "r5": 0.6, "r6": 0.7}
    idx = pd.date_range("2023-01-01", periods=n, freq="D")
    return pd.DataFrame({r: (rng.random(n) < p).astype(int) for r, p in rates.items()}, index=idx)


def test_oracle_never_looks_past_the_cutoff() -> None:
    days = _days()
    cutoff = days.index[40]
    before = TierOracle(days).at(cutoff)
    future = days.copy()
    future.iloc[40:] = 1 - future.iloc[40:]  # rewrite the cutoff day and everything after
    assert TierOracle(future).at(cutoff) == before
    future.iloc[39] = 1 - future.iloc[39]
    assert TierOracle(future).shares(cutoff) != TierOracle(days).shares(cutoff)


def test_oracle_counts_days_strictly_before_the_cutoff() -> None:
    days = _days()
    oracle = TierOracle(days)
    cutoff = days.index[10]
    assert oracle.n_days(cutoff) == 10
    assert oracle.shares(cutoff) == pytest.approx(days.iloc[:10].mean().to_dict())
    assert oracle.end() == oracle.at(days.index[-1] + pd.Timedelta(days=1))


def test_strike_days_reads_the_master_strike_columns() -> None:
    master = pd.DataFrame(
        {
            "event_date": pd.date_range("2024-01-01", periods=3),
            "act_drone_strike_on_ua_kyiv": [0, 2, np.nan],
            "act_drone_strike_on_ua_sumy": [1, 0, 3],
        }
    )
    out = strike_days(master, ["sumy", "kyiv"])
    assert list(out.columns) == ["sumy", "kyiv"]
    assert out.to_numpy().tolist() == [[1, 0], [0, 1], [1, 0]]


# --------------------------------------------------------------------------- #
# writing the tier into the static covariates
# --------------------------------------------------------------------------- #
def _series(names: list[str], tiers: dict[str, int], n: int = 20) -> list[TimeSeries]:
    """Encoded series as the bundles hold them: min-max scaled tier, ordinal region."""
    idx = pd.date_range("2023-01-01", periods=n, freq="D")
    out = []
    for code, name in enumerate(names):
        sc = pd.DataFrame({"region": [float(code)], STATIC_COL: [(tiers[name] - 1) / 2]})
        out.append(
            TimeSeries.from_times_and_values(idx, np.arange(n, dtype=float)).with_static_covariates(sc)
        )
    return out


def test_encoding_is_read_off_the_series() -> None:
    names = ["a", "b", "c", "d"]
    paper = {"a": 1, "b": 2, "c": 3, "d": 2}
    enc = TierEncoding.infer(_series(names, paper), names, paper)
    assert enc.codes == {1: 0.0, 2: 0.5, 3: 1.0}
    with pytest.raises(KeyError):
        enc(4)


def test_restatic_rewrites_only_the_tier() -> None:
    names = ["a", "b", "c"]
    paper = {"a": 1, "b": 2, "c": 3}
    series = _series(names, paper)
    enc = TierEncoding.infer(series, names, paper)
    out = restatic(series, names, {"a": 3, "b": 1, "c": 3}, enc)
    for old, new, want in zip(series, out, [1.0, 0.0, 1.0], strict=True):
        assert list(new.static_covariates.columns) == list(old.static_covariates.columns)
        assert new.static_covariates["region"].iloc[0] == old.static_covariates["region"].iloc[0]
        assert new.static_covariates[STATIC_COL].iloc[0] == want
        assert np.array_equal(new.values(), old.values())
        assert new.time_index.equals(old.time_index)
    # the input is not mutated
    assert [s.static_covariates[STATIC_COL].iloc[0] for s in series] == [0.0, 0.5, 1.0]


# --------------------------------------------------------------------------- #
# forecasters
# --------------------------------------------------------------------------- #
class _Model:
    """A darts-model stand-in that records the static tier it saw."""

    supports_past_covariates = False
    supports_future_covariates = False
    seen: list[tuple[str, list[float]]] = []

    def fit(self, series, **_):
        _Model.seen.append(("fit", [s.static_covariates[STATIC_COL].iloc[0] for s in series]))

    def predict(self, n, series, **_):
        _Model.seen.append(("predict", [s.static_covariates[STATIC_COL].iloc[0] for s in series]))
        return [
            TimeSeries.from_times_and_values(
                pd.date_range(s.end_time() + s.freq, periods=n, freq=s.freq), np.zeros(n)
            )
            for s in series
        ]


def _statics(days: pd.DataFrame, names: list[str], paper: dict[str, int]) -> TierStatics:
    enc = TierEncoding.infer(_series(names, paper), names, paper)
    return TierStatics(TierOracle(days[names]), enc)


def test_global_forecaster_uses_the_tiers_of_its_last_refit() -> None:
    from strikecast.models.adapters import GlobalDartsForecaster

    days = _days(n=80)
    names = list(days.columns)
    paper = dict(zip(names, [1, 1, 2, 2, 3, 3], strict=True))
    statics = _statics(days, names, paper)
    series = _series(names, paper, n=80)

    fc = GlobalDartsForecaster.for_test(_Model)
    fc.restatic = statics.bind(names)
    fc.prepare(None, None)
    _Model.seen.clear()
    fit_cutoff, later = days.index[30], days.index[33]
    fc.fit([s.drop_after(fit_cutoff) for s in series], cutoff=fit_cutoff)
    fc.predict(7, [s.drop_after(later) for s in series], cutoff=later)
    enc = statics.encoding
    want = [enc(statics.tiers_at(fit_cutoff)[r]) for r in names]
    assert _Model.seen == [("fit", want), ("predict", want)]


def test_global_forecaster_without_restatic_is_untouched() -> None:
    from strikecast.models.adapters import GlobalDartsForecaster

    names = ["a", "b"]
    paper = {"a": 1, "b": 3}
    series = _series(names, paper)
    fc = GlobalDartsForecaster.for_test(_Model)
    fc.prepare(None, None)
    _Model.seen.clear()
    cutoff = series[0].time_index[10]
    fc.fit([s.drop_after(cutoff) for s in series], cutoff=cutoff)
    fc.predict(3, [s.drop_after(cutoff) for s in series], cutoff=cutoff)
    assert _Model.seen == [("fit", [0.0, 1.0]), ("predict", [0.0, 1.0])]


class _Inner:
    """Per-group forecaster stand-in: predicts its group's region index."""

    channels = (SINGLE_CHANNEL,)
    retrains = True
    built: list[list[int]] = []

    def __init__(self, indices: list[int]) -> None:
        self.indices = list(indices)
        _Inner.built.append(self.indices)

    def prepare(self, past, future) -> None:
        self.past = past

    def fit(self, train_series, *, cutoff) -> None:
        assert len(train_series) == len(self.indices)

    def predict(self, n, context_series, *, cutoff):
        out = []
        for i, s in zip(self.indices, context_series, strict=True):
            idx = pd.date_range(s.end_time() + s.freq, periods=n, freq=s.freq)
            out.append(TimeSeries.from_times_and_values(idx, np.full(n, float(i))))
        return {SINGLE_CHANNEL: out}


def test_regrouping_forecaster_follows_the_tiers_at_each_refit() -> None:
    names = ["a", "b", "c", "d"]
    schedule = {
        pd.Timestamp("2023-01-11"): {"a": 1, "b": 2, "c": 3, "d": 2},
        pd.Timestamp("2023-01-18"): {"a": 1, "b": 1, "c": 3, "d": 3},
    }
    fc = TierRegroupingForecaster(_Inner, names, lambda cutoff: schedule[pd.Timestamp(cutoff)])
    _Inner.built.clear()
    series = _series(names, {"a": 1, "b": 2, "c": 3, "d": 2}, n=30)
    past = [f"past_{n}" for n in names]
    fc.prepare(past, None)
    for cutoff, groups in [
        (pd.Timestamp("2023-01-11"), [[0], [1, 3], [2]]),
        (pd.Timestamp("2023-01-18"), [[0, 1], [2, 3]]),
    ]:
        _Inner.built.clear()
        fc.fit([s.drop_after(cutoff) for s in series], cutoff=cutoff)
        assert _Inner.built == groups  # Q1: sorted tiers, bundle order within
        preds = fc.predict(7, [s.drop_after(cutoff) for s in series], cutoff=cutoff)
        # every region's prediction comes back in its own position
        assert [p.values()[0, 0] for p in preds[SINGLE_CHANNEL]] == [0.0, 1.0, 2.0, 3.0]
    assert [h[1] for h in fc.history] == [
        {"1": [0], "2": [1, 3], "3": [2]},
        {"1": [0, 1], "3": [2, 3]},
    ]


def test_hurdle_rewrites_both_heads() -> None:
    from strikecast.models.composite import HurdleForecaster

    class Clf(_Model):
        def predict(self, n, series, **kw):
            preds = super().predict(n, series)
            return [p.stack(p) for p in preds]  # two "likelihood" components

    days = _days(n=80)
    names = list(days.columns)
    paper = dict(zip(names, [1, 1, 2, 2, 3, 3], strict=True))
    statics = _statics(days, names, paper)
    series = _series(names, paper, n=80)
    weights = [s.map(lambda v: v * 0 + 1) for s in series]
    fc = HurdleForecaster(
        Clf, _Model, binary_targets=series, count_targets=series, weights=weights,
        clf_past=None, clf_future=None, reg_past=None, reg_future=None,
    )
    fc.restatic = statics.bind(names)
    cutoff = days.index[50]
    _Model.seen.clear()
    fc.fit([s.drop_after(cutoff) for s in series], cutoff=cutoff)
    fc.predict(7, [s.drop_after(cutoff) for s in series], cutoff=cutoff)
    want = [statics.encoding(statics.tiers_at(cutoff)[r]) for r in names]
    assert [seen for _, seen in _Model.seen] == [want] * 4


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def test_unset_tiers_leave_the_config_identity_alone() -> None:
    from strikecast.config.loader import load_experiment

    static = load_experiment("count")
    weekly = load_experiment("count", ["+tiers.mode=weekly"])
    assert static.tiers is None and not static.weekly_tiers
    assert "tiers" not in static.model_dump(mode="json")
    assert weekly.tiers is not None and weekly.weekly_tiers
    assert (weekly.tiers.transform, weekly.tiers.k) == ("asin", 3)
    assert static.resolved_hash() != weekly.resolved_hash()


# --------------------------------------------------------------------------- #
# the real panel (skipped without data/)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def real_oracle(inputs):
    modelled = [r for r, t in inputs.activity_by_region.items() if int(t) >= 1]
    return TierOracle(strike_days(inputs.master, modelled)), dict(inputs.activity_by_region)


def test_full_window_tiers_reproduce_the_paper(real_oracle) -> None:
    oracle, paper = real_oracle
    assert len(oracle.regions) == 20
    assert oracle.end() == {r: int(paper[r]) for r in oracle.regions}


def test_test_start_tiers_differ_for_three_oblasts(real_oracle) -> None:
    oracle, paper = real_oracle
    dates = oracle.days.index
    test_start = dates[int((0.70 + 0.10) * len(dates))]  # TRAIN_VAL_END = 0.7999999999999999
    tiers = oracle.at(test_start)
    changed = {r: (int(paper[r]), t) for r, t in tiers.items() if t != int(paper[r])}
    assert changed == {"kyiv": (2, 1), "chernihiv": (3, 2), "kharkiv": (3, 2)}


def test_regions_activity_json_is_the_reference(fixed_dir) -> None:
    payload = json.loads((fixed_dir / "regions_activity_cat.json").read_text())
    assert set(payload) == {"little", "low", "medium", "high"}
