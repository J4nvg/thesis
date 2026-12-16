# Weekly activity tiers: proposed text (peer review, December 2026)

Drafted 2026-12-14 on branch `weekly-tiers`. **Nothing here has been put into
`Writtenwork/`**; it is a proposal for Jan. Numbers marked `[TBD]` come from
the rerun (`runs_publication_weekly_tiers`) and the before/after comparison.

The rule, as implemented (`src/strikecast/data/tiers.py`, `+tiers.mode=weekly`):
at every weekly refit, each modelled oblast's share of days with at least one
strike is computed over all days before the refit; its arcsine square root is
clustered into three tiers by exact one-dimensional k-means, numbered from the
lowest centroid up. On the full window this reproduces the paper's tiers for
all 20 modelled oblasts; at the first test refit (data to 4 Aug 2024) three
oblasts sit one tier lower: Kyiv (2→1), Chernihiv (3→2) and Kharkiv (3→2).

---

## (a) Section 3, tier paragraph (replaces the last three sentences of main.tex l.178)

> The tier boundaries in Figure 1 describe the full 847-day window and are used
> only to describe the data and to group results. The models never see them.
> Instead, at every weekly refit each oblast's tier is recomputed from the days
> before the refit: its share of days with at least one strike is transformed
> with the arcsine square root, the standard variance-stabilising transform for
> proportions, and clustered into three tiers by exact one-dimensional k-means
> (Wang & Song, 2011). On the full window this reproduces the three tiers of
> Figure 1. The five Tier-0 regions, where incidence is near or exactly zero
> (at most one strike day in the training period), are excluded from the
> modelling dataset.

Optional robustness clause, end of the paragraph or in a footnote:

> The tiers do not depend on this choice: a plain square root, or
> maximum-likelihood clustering under a binomial model, gives the same tiers on
> the full window and at the start of the test period.

## (b) Backtest description (one sentence after the retraining schedule, ~l.377)

> The activity tier, used as a static covariate and to form the Activity
> groups, is recomputed at each weekly retraining from data available at that
> point, so a region can change tier, and therefore Activity group, during the
> backtest; in the test period this happened five times, for Kyiv,
> Chernihiv and Kharkiv.

(Confirmed from the rerun logs, 2026-12-16: test refits 2024-08-05 to
2025-01-13 move Kyiv 1→2 (2 Sep), 2→1 (16 Sep), 1→2 (7 Oct), and
Chernihiv and Kharkiv 2→3 (2 Dec), so the last test weeks have the paper's
tiers. Validation adds two moves, Kyiv 1→2 (15 Jun) and back (22 Jun).)

## (c) Reviewer reply

> We thank the reviewer for this point. In the submitted version the tiers were
> cut once on the full sample, so validation and test outcomes entered the
> models through the static tier covariate, the Activity grouping and the
> feature selection. We now recompute each oblast's tier at every weekly
> retraining from the data available at that time (expanding window), using
> one-dimensional k-means on the arcsine square root of the share of strike
> days. The arcsine square root makes the sampling noise of the share equal
> across oblasts (its variance is about 1/(4n) whatever the share), so k-means,
> which measures every gap with the same ruler, does not split the busiest
> oblasts on noise. Up to second order this is the same as maximum-likelihood
> clustering under a binomial model (Banerjee et al., 2005, JMLR 6), and both
> give identical tiers here. On the full window the rule reproduces the
> original tiers exactly; during the test period three oblasts (Kyiv, Chernihiv and
> Kharkiv) sit in a lower tier for part of the period. The feature selector is fit with the tiers at the end of
> its training window, and Chronos-2, which is fit once, receives no tier input.
> All models were re-tuned and re-evaluated. [TBD: effect on the headline
> results, e.g. "The pooled Skill Scores change by at most x, the rankings in
> Tables 3-4 are unchanged, and the share of importance held by the tier falls
> from 44% to y%."] The tiers in Figure 1 and in the per-tier results
> (Section 5.x) are now described as a grouping for reporting only, fixed on
> the full sample.
>
> Following the reviewer's request, we also checked the other features for
> look-ahead. [TBD: one or two sentences from the leakage audit.]

---

### Notes for Jan (not for the paper)

- **What is unchanged and needs disclosing:** the Tier-0 exclusion (based on
  the full window; on training data alone the excluded oblasts have 0-1 strike
  days, but Rivne, which is modelled, has only 2) and the per-tier reporting
  strata (end-of-sample tiers, identical to Figure 1).
- **Citations:** the chapter text cites only Wang & Song (2011). The reply
  adds Banerjee et al. (2005); Cohen's h, Bartlett (1947), Anscombe (1948) and
  Warton & Hui (2011) are available if a reviewer asks about the transform
  (see the artifact).
- The paper's "natural breakpoints ... rather than an algorithmic procedure"
  wording (l.178) should go: the tiers are now exactly Jenks natural breaks
  (1D k-means), i.e. an algorithmic procedure.
