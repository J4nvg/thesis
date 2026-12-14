"""Point-in-time activity tiers (peer-review revision, December 2026).

The thesis cut the activity tiers once, on strike days over the full 847-day
window (``data/fixed/regions_activity_cat.json``). Validation and test days
therefore shaped three model inputs: the ``Activity_Level`` static covariate,
the Activity-paradigm grouping and the feature selector's static column. This
module recomputes the tier from data before a cutoff only, which is what an
operator could do at each weekly refit.

The rule (decided 2026-12-14, see ``docs/peer_review/weekly_tiers_text.md``):

* ``p`` = an oblast's share of days with at least one drone strike, over every
  day strictly before the cutoff (an expanding window);
* ``arcsin(sqrt(p))``, the variance-stabilising transform for a proportion: its
  sampling variance is about ``1/(4n)`` whatever ``p`` is, so every oblast is
  measured with the same noise;
* exact one-dimensional k-means with ``k = 3`` (dynamic programming, Wang & Song
  2011), clusters numbered 1..k from the lowest centroid up.

The clustering runs over the modelled oblasts only (the 20 that survive the
tier-0 filter of ``build_panel``; that filter stays as it is and is disclosed).
On the full window this rule reproduces the paper's tiers for all 20 oblasts.

Everything here is pure numpy/pandas; darts is imported lazily by
:func:`restatic` only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from darts import TimeSeries

__all__ = [
    "STATIC_COL",
    "TRANSFORMS",
    "TierEncoding",
    "TierOracle",
    "TierStatics",
    "kmeans_1d",
    "restatic",
    "strike_days",
    "tiers_from_shares",
]

#: The static covariate the tier is stored in (``SeriesConfig.static_cols``).
STATIC_COL = "Activity_Level"

#: Prefix of the per-oblast strike-count columns in the master parquet.
STRIKE_PREFIX = "act_drone_strike_on_ua_"

Transform = Literal["asin", "sqrt", "none"]

#: ``p -> scale the clustering runs on``. ``asin`` is the chosen rule; ``sqrt``
#: and ``none`` exist for the robustness check reported in the text.
TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "asin": lambda p: np.arcsin(np.sqrt(np.clip(p, 0.0, 1.0))),
    "sqrt": lambda p: np.sqrt(np.clip(p, 0.0, 1.0)),
    "none": lambda p: np.asarray(p, dtype=float),
}


# --------------------------------------------------------------------------- #
# exact 1D k-means
# --------------------------------------------------------------------------- #
def kmeans_1d(x: Sequence[float] | np.ndarray, k: int) -> np.ndarray:
    """Exact 1D k-means by dynamic programming; labels ``0..k-1`` by centroid.

    Minimises the within-cluster sum of squares over all partitions of the
    sorted values into ``k`` contiguous groups (Fisher 1958; Wang & Song 2011),
    so the result is the global optimum, not a random-start heuristic. Ties in
    the input keep their original order (stable sort), which makes the labels
    deterministic. With fewer distinct values than ``k`` some clusters hold
    equal values; every label ``0..k-1`` is still used when ``len(x) >= k``.
    """
    values = np.asarray(x, dtype=float)
    n = len(values)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if n < k:
        raise ValueError(f"cannot split {n} values into {k} clusters")
    order = np.argsort(values, kind="stable")
    xs = values[order]
    c1 = np.concatenate([[0.0], np.cumsum(xs)])
    c2 = np.concatenate([[0.0], np.cumsum(xs * xs)])

    def cost(i: int, j: int) -> float:  # SSE of xs[i:j]
        s = c1[j] - c1[i]
        return float(c2[j] - c2[i] - s * s / (j - i))

    best = np.full((k + 1, n + 1), np.inf)
    back = np.zeros((k + 1, n + 1), dtype=int)
    best[0, 0] = 0.0
    for q in range(1, k + 1):
        for j in range(q, n + 1):
            for i in range(q - 1, j):
                v = best[q - 1, i] + cost(i, j)
                if v < best[q, j] - 1e-15:
                    best[q, j] = v
                    back[q, j] = i
    labels_sorted = np.zeros(n, dtype=int)
    j = n
    for q in range(k, 0, -1):
        i = back[q, j]
        labels_sorted[i:j] = q - 1
        j = i
    out = np.empty(n, dtype=int)
    out[order] = labels_sorted
    return out


def tiers_from_shares(
    shares: Mapping[str, float], *, k: int = 3, transform: Transform = "asin"
) -> dict[str, int]:
    """``region -> tier`` (``1..k``, 1 = least active) from strike-day shares."""
    regions = list(shares)
    p = np.array([shares[r] for r in regions], dtype=float)
    labels = kmeans_1d(TRANSFORMS[transform](p), k)
    return {r: int(lab) + 1 for r, lab in zip(regions, labels, strict=True)}


# --------------------------------------------------------------------------- #
# the oracle: tiers at a cutoff, from strike days before it
# --------------------------------------------------------------------------- #
def strike_days(master: pd.DataFrame, regions: Sequence[str]) -> pd.DataFrame:
    """Daily 0/1 strike indicator per region, indexed by ``event_date``.

    Built from the master parquet's ``act_drone_strike_on_ua_<region>`` counts
    (the same columns the paper's tiers were counted on), never from an
    experiment's target, so the damage family gets the same tiers as the rest.
    """
    missing = [r for r in regions if f"{STRIKE_PREFIX}{r}" not in master.columns]
    if missing:
        raise KeyError(f"no strike column for regions {missing}")
    frame = master[["event_date", *[f"{STRIKE_PREFIX}{r}" for r in regions]]].copy()
    frame["event_date"] = pd.to_datetime(frame["event_date"])
    frame = frame.sort_values("event_date").set_index("event_date")
    frame.columns = list(regions)
    if frame.index.has_duplicates:
        raise ValueError("master has duplicate event_date rows")
    return (frame.fillna(0) > 0).astype(np.int64)


@dataclass
class TierOracle:
    """Tiers of a fixed set of regions at any cutoff, using days ``< cutoff``.

    ``cutoff`` follows the engine's :class:`~strikecast.backtest.protocols.Fold`
    convention: the first timestamp NOT in the training window, so
    ``drop_after(cutoff)`` and this oracle see exactly the same days.
    """

    days: pd.DataFrame
    k: int = 3
    transform: Transform = "asin"
    _cache: dict[pd.Timestamp, dict[str, int]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.transform not in TRANSFORMS:
            raise ValueError(f"unknown transform {self.transform!r}; known: {sorted(TRANSFORMS)}")
        self._dates = pd.DatetimeIndex(self.days.index)
        self._cum = np.vstack(
            [np.zeros(self.days.shape[1], dtype=np.int64), self.days.to_numpy().cumsum(axis=0)]
        )

    @property
    def regions(self) -> list[str]:
        return list(self.days.columns)

    def n_days(self, cutoff: pd.Timestamp) -> int:
        """Number of days strictly before ``cutoff``."""
        return int(self._dates.searchsorted(pd.Timestamp(cutoff), side="left"))

    def shares(self, cutoff: pd.Timestamp) -> dict[str, float]:
        n = self.n_days(cutoff)
        if n == 0:
            raise ValueError(f"no days before cutoff {cutoff}")
        return {r: float(v) / n for r, v in zip(self.regions, self._cum[n], strict=True)}

    def at(self, cutoff: pd.Timestamp) -> dict[str, int]:
        """``region -> tier`` from the days before ``cutoff`` (cached)."""
        key = pd.Timestamp(cutoff)
        if key not in self._cache:
            self._cache[key] = tiers_from_shares(
                self.shares(key), k=self.k, transform=self.transform
            )
        return dict(self._cache[key])

    def end(self) -> dict[str, int]:
        """Tiers on the full window (every day the oracle holds)."""
        return self.at(self._dates[-1] + pd.Timedelta(days=1))


# --------------------------------------------------------------------------- #
# writing a tier into a series' static covariates
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TierEncoding:
    """``tier -> encoded static value``, as the bundle's encoder wrote it.

    The bundles run darts' ``StaticCovariatesTransformer`` over the static
    columns (``Activity_Level`` is numeric, so it is min-max scaled: tiers
    1, 2, 3 become 0.0, 0.5, 1.0). The mapping is read off the encoded series
    and the paper tiers they were built from, so a different encoder would be
    picked up rather than assumed.
    """

    codes: dict[int, float]

    @classmethod
    def infer(
        cls,
        series: Sequence[TimeSeries],
        region_names: Sequence[str],
        reference_tiers: Mapping[str, Any],
        column: str = STATIC_COL,
    ) -> TierEncoding:
        codes: dict[int, float] = {}
        for ts, region in zip(series, region_names, strict=True):
            sc = ts.static_covariates
            if sc is None or column not in sc.columns:
                raise ValueError(f"series of {region!r} carries no static {column!r}")
            tier, value = int(reference_tiers[region]), float(sc[column].iloc[0])
            if tier in codes and not np.isclose(codes[tier], value):
                raise ValueError(
                    f"tier {tier} is encoded both as {codes[tier]} and {value}; "
                    "the static encoder is not a function of the tier"
                )
            codes[tier] = value
        return cls(codes)

    def __call__(self, tier: int) -> float:
        try:
            return self.codes[int(tier)]
        except KeyError:
            raise KeyError(
                f"tier {tier} has no known encoding (known: {sorted(self.codes)}); "
                "the reference tiers must contain every tier the rule can produce"
            ) from None


def restatic(
    series: Sequence[TimeSeries],
    region_names: Sequence[str],
    tiers: Mapping[str, int],
    encoding: TierEncoding,
    column: str = STATIC_COL,
) -> list[TimeSeries]:
    """Copies of ``series`` whose ``column`` static holds the given tiers.

    Every other static column (the encoded ``region``) and the column order are
    kept; values and time index are untouched.
    """
    out = []
    for ts, region in zip(series, region_names, strict=True):
        sc = ts.static_covariates
        if sc is None or column not in sc.columns:
            raise ValueError(f"series of {region!r} carries no static {column!r}")
        new = sc.copy()
        new[column] = float(encoding(tiers[region]))
        out.append(ts.with_static_covariates(new))
    return out


@dataclass
class TierStatics:
    """Everything a forecaster needs to rewrite the tier at a cutoff.

    One instance serves a whole stage; :meth:`bind` gives the per-group callable
    the forecasters hold (``restatic(series, cutoff) -> series``), whose
    positions are the group's regions.
    """

    oracle: TierOracle
    encoding: TierEncoding
    column: str = STATIC_COL

    def tiers_at(self, cutoff: pd.Timestamp) -> dict[str, int]:
        return self.oracle.at(cutoff)

    def bind(
        self, region_names: Sequence[str]
    ) -> Callable[[Sequence[TimeSeries], pd.Timestamp], list[TimeSeries]]:
        names = list(region_names)

        def apply(series: Sequence[TimeSeries], cutoff: pd.Timestamp) -> list[TimeSeries]:
            if len(series) != len(names):
                raise ValueError(
                    f"tier statics bound to {len(names)} regions got {len(series)} series"
                )
            return restatic(series, names, self.oracle.at(cutoff), self.encoding, self.column)

        return apply
