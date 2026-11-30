# MarketLane — Executive business summary

## Recommendation
Use the offline customer-month model as a **decision-support ranking**, not as an automatic contact instruction. The target is probability of a successfully delivered order placed during the month. It is not an estimate of the causal benefit of a call. The fitted model achieved holdout ROC-AUC **0.652** on October–December 2025. At a 0.5 threshold, precision was **0.647** and recall **0.203**. The monthly 900 lowest-propensity customers had a purchase rate of **0.241**, versus **0.362** for the simple service-risk heuristic (pooled holdout customer-months). Interpret this as ranking performance only.

## Three concrete findings
1. The modelling population contains **79,470** eligible customer-months across 18 months; train contains **63,870**, holdout contains **15,600**. Holdout purchase prevalence is **41.9%**.
2. November 2024 had **1,609** delivered-order buyers and December had **1,624**; **743** bought in both, **881** were December-only, and **866** were November-only. One-month inactivity therefore does not establish permanent churn.
3. Outreach comprised **10,656** attempts at the stated INR 300 each (snapshot total **INR 3,196,800**). Monthly attempts ranged from **49** to **791**; compare with the 900 monthly slot limit.

## Modelling and operating interpretation
The model uses ten historical signals across purchase, fulfilment, support, engagement, and category breadth. Features are built as-of the first day of each prediction month; training-only medians and standardization are applied before fitting `statsmodels.Logit` by Newton maximum likelihood. The model's likelihood-ratio statistic is **3768.25** (p=0). See coefficient table for adjusted associations and uncertainty.

## Caveats and next decision
- Data are synthetic; performance may not transfer to real operations.
- Final outcomes are retrospective; only timestamp-observable historical events are predictors.
- The outreach comparison is observational and selected customers differ from non-contacted customers; it cannot prove calls caused purchases.
- Customer-month rows repeat customers; simple chi-square and rank tests can overstate precision because within-customer dependence and multiple testing are not fully modelled.
- The model predicts purchasing, not who is persuadable or who benefits from intervention. A randomized controlled test is needed to estimate incremental outreach impact.
- Use a top-900 review queue only as a pilot hypothesis, with service severity/safeguarding rules alongside the score.
