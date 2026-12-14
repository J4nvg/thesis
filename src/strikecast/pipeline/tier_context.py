"""Wiring for point-in-time activity tiers (``+tiers.mode=weekly``).

One function per question a stage asks:

* :func:`tier_statics` -- the :class:`~strikecast.data.tiers.TierStatics` of a
  stage (oracle + encoding), or ``None`` when the run uses the thesis' static
  tiers;
* :func:`attach` -- give a forecaster the per-group ``restatic`` callable;
* :func:`activity_factory` -- the :class:`~strikecast.backtest.grouping.
  TierRegroupingForecaster` the Activity paradigm runs as.

The oracle is built from the master parquet's strike columns (the columns the
paper's tiers were counted on), restricted to the modelled regions, and cached
per process: every stage of a job shares it.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from strikecast.data.tiers import TierEncoding, TierOracle, TierStatics, strike_days

if TYPE_CHECKING:
    from darts import TimeSeries

    from strikecast.config.schema import ExperimentConfig

__all__ = ["activity_factory", "attach", "oracle_for", "tier_statics"]

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=8)
def _oracle(
    fixed_dir: str, dataset_dir: str, regions: tuple[str, ...], k: int, transform: str
) -> TierOracle:
    from strikecast.data.load import load_inputs  # noqa: PLC0415

    inputs = load_inputs(fixed_dir, dataset_dir)
    oracle = TierOracle(strike_days(inputs.master, regions), k=k, transform=transform)  # type: ignore[arg-type]
    logger.info(
        "point-in-time tiers: %d regions, %d days, k=%d on %s(share); full-window tiers %s",
        len(regions),
        len(oracle.days),
        k,
        transform,
        oracle.end(),
    )
    return oracle


def oracle_for(cfg: ExperimentConfig, region_names: Sequence[str]) -> TierOracle | None:
    """The tier oracle of this run, or ``None`` for static (thesis) tiers."""
    if cfg.tiers is None:
        return None
    return _oracle(
        str(cfg.data.fixed_dir),
        str(cfg.data.dataset_dir),
        tuple(region_names),
        int(cfg.tiers.k),
        str(cfg.tiers.transform),
    )


def tier_statics(
    cfg: ExperimentConfig,
    region_names: Sequence[str],
    reference_series: Sequence[TimeSeries],
    reference_tiers: Mapping[str, Any],
) -> TierStatics | None:
    """Oracle + static encoding for a stage, or ``None`` for static tiers.

    ``reference_series`` are encoded target series in ``region_names`` order
    whose ``Activity_Level`` static still holds ``reference_tiers`` (the paper
    map); the encoding ``tier -> static value`` is read off them.
    """
    oracle = oracle_for(cfg, region_names)
    if oracle is None:
        return None
    encoding = TierEncoding.infer(reference_series, region_names, reference_tiers)
    missing = [t for t in range(1, oracle.k + 1) if t not in encoding.codes]
    if missing:
        raise ValueError(
            f"the static encoder never saw tiers {missing}; cannot encode point-in-time tiers"
        )
    return TierStatics(oracle, encoding)


def attach(forecaster: Any, statics: TierStatics | None, names: Sequence[str]) -> Any:
    """Give ``forecaster`` the tier rewrite for ``names``; no-op when ``None``.

    Forecasters without a ``restatic`` slot (ARIMA's ``LocalDartsForecaster``,
    which never reads static covariates) are returned unchanged.
    """
    if statics is not None and hasattr(forecaster, "restatic"):
        forecaster.restatic = statics.bind(names)
    return forecaster


def activity_factory(
    build: Callable[[list[int]], Any],
    statics: TierStatics,
    region_names: Sequence[str],
) -> Any:
    """The Activity paradigm as one forecaster that regroups at every refit."""
    from strikecast.backtest.grouping import TierRegroupingForecaster  # noqa: PLC0415

    names = list(region_names)

    def factory(indices: list[int]) -> Any:
        return attach(build(indices), statics, [names[i] for i in indices])

    return TierRegroupingForecaster(factory, names, statics.tiers_at)
