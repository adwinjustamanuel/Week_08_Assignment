# Week_08_Assignment

# MarketLane: Repeat-Purchase & Service-Recovery Challenge

**Completed assignment report**  
**Scope:** Business understanding, relational data investigation, customer-month construction, exploratory analysis, leakage-safe feature engineering, hypothesis testing, logistic regression using maximum likelihood estimation (MLE), and chronological offline evaluation.  
**Data period:** January 2024–December 2025  
**Modelling period:** July 2024–December 2025  
**Currency:** Indian Rupees (INR)

---

## 1. Problem statement

MarketLane is a growing Indian online retailer selling household goods, grocery and pantry products, personal care, and other essentials. Some customers stop purchasing after delayed deliveries, unsatisfactory service interactions, or declining app engagement. The service-recovery team currently prioritizes customers mainly through operational rules based on recent late deliveries and support problems, with a limited number of proactive check-ins.

The team has capacity for **up to 900 customer-outreach attempts per month**. Each attempt is estimated to cost **INR 300** in operational effort. The current process does not use a trained predictive model.

### Business objective

Build an interpretable, offline model that estimates each eligible customer's probability of making at least one successfully fulfilled purchase during a given month. The score may support a service-team review queue when combined with service severity and operational rules.

### Prediction question

> At 00:00 on the first day of a month, for each customer who registered before that date, what is the probability that the customer will place at least one order during that month that ultimately reaches `DELIVERED` status?

### Target and population definitions

| Item | Definition |
|---|---|
| Prediction grain | One row per `customer_id` × prediction month |
| Prediction timestamp | 00:00 on the first day of the prediction month |
| Eligible customer | `registered_at` is strictly earlier than the prediction-month start |
| Primary target | `purchased = 1` if at least one order placed in the month ultimately has `order_status = DELIVERED`; otherwise `0` |
| Secondary target 1 | `purchase_frequency`: number of qualifying delivered orders placed in the month |
| Secondary target 2 | `purchase_amount`: sum of qualifying `order_items.line_total_inr` in INR; shipping fees excluded |
| Modelling months | July 2024–December 2025 (18 months) |
| Training period | July 2024–September 2025 |
| Holdout period | October–December 2025 |

Cancelled and returned orders are excluded from the assignment's qualifying-purchase definition. The target is retrospective because final fulfilment and return outcomes are only known after the order is placed. It must not be used as a feature for its own prediction month.

### Business KPIs

1. Delivered-purchase rate among customers reviewed or contacted.
2. Outreach attempts and operational spend per month, relative to the 900-attempt capacity and INR 300 per attempt.
3. Ultimately, incremental delivered purchases caused by outreach. This third KPI requires a randomized experiment or another credible causal design; it cannot be identified from the observational outreach records alone.

---

## 2. Business framing: outcome, deconstruction, alternatives, trade-offs, signals

### Outcome

Success means giving the service team a useful, timely way to review customers before the month begins, while respecting the monthly capacity limit. The model should complement—not replace—service-severity rules and human review.

### Deconstruction

- **Shopping behaviour:** purchase recency, frequency, merchandise spend, basket value, and category breadth.
- **Fulfilment experience:** delivered orders, late deliveries, and the time at which delivery became observable.
- **Customer support:** ticket openings, unresolved tickets as of the cutoff, and feedback submitted before the cutoff.
- **Engagement:** app sessions, product views, and add-to-cart activity.
- **Existing outreach:** contact timing, reason, channel, and result. Historical contact selection is operational rather than randomized.

### Alternatives

1. Continue a transparent rule-based queue using recent late deliveries and support problems.
2. Use simple recency/frequency thresholds to identify customers whose purchasing activity has weakened.
3. Train an interpretable customer-month logistic regression model and use its score as one input to a review queue.

### Trade-offs

A predictive score can help rank customers consistently, but false alarms consume limited staff capacity and missed customers may continue to have poor experiences. A model also introduces data-quality, monitoring, and explainability requirements. Most importantly, purchase propensity is not the same as treatment response: predicting who is unlikely to purchase does not show who can be persuaded by a call.

### Signals

The approach is promising if historical features are available at the prediction cutoff, the model performs on later unseen months, the ranking is useful within the 900-slot constraint, and the results are stable enough to support a controlled pilot. Relevant offline measures include ROC-AUC, precision, recall, confusion matrix, score-band purchase rates, and comparison with a transparent rule baseline.

---

## 3. Source data and relational structure

The assignment supplies ten linked synthetic CSV tables rather than one flat modelling table.

| Table | Rows | Role / key fields |
|---|---:|---|
| `customers` | 5,200 | Customer master; `customer_id` primary key |
| `products` | 480 | Product catalogue; `sku` primary key |
| `warehouses` | 8 | Warehouse master; `warehouse_id` primary key |
| `orders` | 48,680 | Order attempts; `order_id` primary key |
| `order_items` | 104,246 | Basket lines; `order_item_id` primary key |
| `deliveries` | 48,680 | Delivery record per order; `delivery_id` primary key, `order_id` reference |
| `app_sessions` | 149,218 | App/web activity; `session_id` is logically unique but has duplicate ingestions |
| `support_tickets` | 5,328 | Customer support cases; `ticket_id` primary key |
| `customer_feedback` | 29,012 | Order feedback; `feedback_id` primary key |
| `service_outreach` | 10,656 | Service-recovery attempts; `outreach_id` primary key |

### ER diagram

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : places
    CUSTOMERS ||--o{ APP_SESSIONS : generates
    CUSTOMERS ||--o{ SUPPORT_TICKETS : opens
    CUSTOMERS ||--o{ SERVICE_OUTREACH : receives
    CUSTOMERS ||--o{ CUSTOMER_FEEDBACK : submits
    WAREHOUSES ||--o{ ORDERS : fulfils
    ORDERS ||--|{ ORDER_ITEMS : contains
    PRODUCTS ||--o{ ORDER_ITEMS : referenced_by
    ORDERS ||--o| DELIVERIES : has
    ORDERS ||--o{ SUPPORT_TICKETS : relates_to
    ORDERS ||--o| CUSTOMER_FEEDBACK : receives
```

### Join and data-quality decisions

- The 372 duplicate `session_id` ingestions were investigated and deduplicated, retaining one record per session. This leaves **148,846 sessions**.
- There are **5,200 unique customers** and **48,680 unique orders**.
- No orphan order IDs were found in `order_items`; no orders were missing a customer reference.
- Cancelled orders naturally have null shipping/delivery timestamps. Open tickets may naturally have null `resolved_at`. These are structural missing values, not automatically data errors.
- A small number of app sessions lack device or traffic-source metadata; missingness is retained rather than inventing values.
- Order-level merchandise totals are aggregated before joining to other one-to-many tables. This prevents order values from being multiplied by basket lines, tickets, sessions, or outreach records.
- Historical status and event timestamps are treated as point-in-time information. Final status is not assumed to have been known before `status_updated_at`.

### Main data-quality checks

| Check | Result |
|---|---:|
| Duplicate session IDs identified | 372 |
| Sessions after deduplication | 148,846 |
| Unique customers | 5,200 |
| Unique orders | 48,680 |
| Orphan order IDs in order items | 0 |
| Orders missing customer reference | 0 |
| Duplicate customer-month rows | 0 |
| Modelling months | 18 |
| Delivered orders in target construction period | 39,971 |

---

## 4. Exploratory analysis and customer behaviour

### Order outcomes and sales

Order attempts are not equivalent to successful purchases. The analysis distinguishes `DELIVERED`, `CANCELLED`, and `RETURNED` outcomes. Merchandise sales are calculated from item line totals and exclude shipping fees.

The supplied analysis outputs include:

- `monthly_order_status.csv` — monthly counts by final order status.
- `monthly_sales.csv` — delivered-order counts and merchandise sales.
- `eda_order_status.png` — order-status exploration.
- `eda_sales.png` — sales exploration.
- `table_inventory.csv` — table-level row counts, null counts, and duplicate counts.

The monthly modelling population grows as more customers register. Therefore, raw buyer counts and sales should be interpreted alongside the eligible customer-month denominator and purchase rate.

### November–December 2024 buyer transition

Buyers are defined using the month in which the order was placed and the eventual `DELIVERED` status.

| Buyer group | Customers |
|---|---:|
| Active in both November and December | 743 |
| December only (not active in November) | 881 |
| November only (not active in December) | 866 |
| November buyers | 1,609 |
| December buyers | 1,624 |

**Interpretation:**

1. There is a substantial group of buyers active in both adjacent months, but many buyers appear in only one of the two months.
2. December-only buyers should not automatically be labelled newly acquired; they may have purchased earlier and skipped November.
3. November-only buyers should not automatically be labelled permanently churned. One month without a purchase is insufficient evidence of permanent churn because purchasing can be irregular or seasonal.
4. A December order can count toward December's retrospective target even if fulfilment occurs in January, because the target month is determined by `placed_at`. That later delivery must not be treated as information available at the start of December.

---

## 5. Synthetic customer journey

A customer with a meaningful history was selected reproducibly using the highest number of order attempts. The chronological trace is available in `solution/customer_journey.csv` in the completed package.

The trace follows the available relationships:

`customers → app_sessions → orders → order_items → deliveries → support_tickets / customer_feedback → service_outreach`

The journey is used to verify joins, timestamps, basket calculations, delivery delays, feedback, support interactions, and outreach history before aggregating behaviour across the full customer population.

**Point-in-time interpretation:** at any historical timestamp, the business could only know events that had already occurred. An order's eventual final status, a future delivery, feedback submitted later, or a ticket resolution that had not yet occurred cannot be used as though it were known earlier.

---

## 6. Existing service-recovery process

### Outreach volume and cost

There were **10,656 outreach attempts** in the supplied snapshot. At INR 300 per attempt, the total estimated cost is:

**10,656 × INR 300 = INR 3,196,800**

At full capacity, 900 attempts per month would cost **INR 270,000 per month**.

The historical monthly outreach attempt counts ranged from **49 to 791**, so the observed monthly totals were below the stated 900-attempt limit. The monthly breakdown, unique-customer counts, estimated cost, and capacity utilization are in `outreach_monthly.csv`.

### Reasons for outreach

| Reason | Attempts | Distinct customers |
|---|---:|---:|
| Recent Late Delivery | 7,414 | 3,304 |
| Proactive Check-in | 1,640 | 1,404 |
| Prior Support Issue | 1,602 | 1,079 |
| **Total attempts** | **10,656** | — |

### Interpretation and operational weakness

Recent late delivery is the dominant recorded reason for outreach. The current process is therefore strongly oriented toward known service incidents. It may not systematically identify customers whose purchase behaviour or engagement is weakening before a new service complaint occurs.

A comparison of later purchase rates between contacted and non-contacted customers is observational. Contacted customers were selected partly because they had service problems, so the groups differ before contact. This selection bias/confounding means that the comparison does **not** establish that outreach caused a purchase or prevented churn.

---

## 7. Hypotheses and non-ML baseline

The investigation considers the following hypotheses. These are testable expectations, not guaranteed causal relationships.

| Hypothesis | Feature idea | Expected signal | Evidence / test |
|---|---|---|---|
| Customers with more recent purchases are more likely to purchase again | Delivered orders in prior 1, 3, and 6 months; days since last purchase | Positive for order counts; negative for days since last purchase | Cohort purchase rates, rank tests, adjusted logistic regression |
| Higher recent merchandise spend is associated with future purchase | Merchandise sales and average basket in prior 3 and 6 months | Generally positive | Spend cohorts and regression coefficient |
| Recent late deliveries are associated with lower future purchase | Count and average lateness of observable prior deliveries | Negative | Late-delivery cohorts and regression coefficient |
| Recent support activity may indicate service friction | Tickets opened in prior 3 months; unresolved tickets at cutoff | Expected negative, potentially uncertain | Ticket cohorts and regression coefficient |
| Recent app engagement is associated with future purchase | Sessions in prior month, product views, add-to-cart events | Expected positive | Engagement cohorts and regression coefficient |
| Broader product-category purchasing may indicate stronger customer engagement | Distinct categories purchased in prior 6 months | Positive | Category-breadth cohorts and regression coefficient |
| Better historical feedback may be associated with future purchasing | Average rating submitted before cutoff | Positive or uncertain | Rating cohorts and regression coefficient |

### Rule-based baseline

A transparent service-risk score is calculated as:

`risk_score = 2 × late_deliveries_3m + 2 × unresolved_tickets_asof + tickets_3m + 0.2 × orders_3m`

Customers can be ranked using this score as a non-ML comparison. Severe unresolved cases may also be reserved for mandatory review regardless of score. The rule is a baseline for comparison, not a proven intervention policy.

---

## 8. Customer-month modelling dataset

The eligible population is generated separately for every month from July 2024 through December 2025. Each customer registered before the month start contributes one row, including customers who make no qualifying purchase in that month.

The final panel contains:

- **79,470 eligible customer-month rows** across 18 months.
- **63,870 training rows** from July 2024 through September 2025.
- **15,600 holdout rows** from October through December 2025.
- No duplicate `customer_id` × month rows.

The model dataset retains identifiers, the three target variables, historical features, and a chronological train/holdout indicator. The full prepared dataset is `solution/customer_month_features.csv`.

### Target construction

For each customer-month:

- `purchased = 1` if one or more orders were placed during the month and eventually had `order_status == DELIVERED`; otherwise `0`.
- `purchase_frequency` is the count of those qualifying delivered orders.
- `purchase_amount` is the sum of `order_items.line_total_inr` for those qualifying orders. Shipping fees are excluded.

A missing purchase is represented by a customer-month row with zero targets; it is not dropped as a missing customer observation.

---

## 9. Leakage-safe feature engineering

Features are calculated only from information observable strictly before the first day of the prediction month.

| Feature family | Example features | Historical window / availability rule |
|---|---|---|
| Purchase history | `orders_1m`, `orders_3m`, `orders_6m` | Prior calendar windows; order status must have been known before cutoff |
| Monetary history | `sales_3m`, `sales_6m`, `avg_basket_3m` | Prior qualifying orders; merchandise line totals only |
| Purchase recency | `days_since_last_purchase` | Most recent qualifying historical purchase before cutoff |
| Fulfilment | `late_deliveries_3m`, `avg_days_late_3m` | Delivery must have occurred before cutoff |
| Support | `tickets_3m`, `unresolved_tickets_asof` | Ticket opened before cutoff; resolution counts only if `resolved_at` is before cutoff |
| Feedback | `avg_rating_history` | Feedback `submitted_at` must be before cutoff |
| Engagement | `sessions_1m`, `add_to_cart_1m` | Session timestamp must be before cutoff |
| Category breadth | `category_breadth_6m` | Categories from qualifying historical purchase lines only |

### Explicit leakage controls

1. All feature event timestamps must be strictly earlier than the prediction cutoff.
2. A historical delivered-order status is accepted only when its `status_updated_at` and delivery timestamp are before the cutoff.
3. A ticket is treated as unresolved at the cutoff if `resolved_at` is null or on/after the cutoff.
4. Current-month orders, sessions, tickets, feedback, and outreach are excluded from that month's predictors.
5. Missing count-like historical features are represented as zero where no prior event exists. Recency and rating remain missing when there is no history and are imputed using training data only during model preprocessing.

The full definitions and availability rules are documented in `solution/feature_dictionary.csv`.

---

## 10. Cohort analysis and statistical tests

Cohort tables compare purchase rate, mean purchase frequency, and mean purchase amount across feature groups. Selected results from the training/development period include:

| Feature cohort | Group | Customer-months | Purchase rate |
|---|---|---:|---:|
| `orders_3m` | 0–1 prior orders (first bin) | 42,397 | 32.39% |
| `orders_3m` | 2 prior orders | 11,370 | 39.27% |
| `orders_3m` | 3 or more prior orders | 10,103 | 44.80% |
| `late_deliveries_3m` | 0 late deliveries | 49,644 | 37.61% |
| `late_deliveries_3m` | 1 late delivery | 12,286 | 29.65% |
| `late_deliveries_3m` | 2 late deliveries | 1,734 | 21.86% |
| `late_deliveries_3m` | 3 late deliveries | 190 | 15.79% |

These descriptive results are consistent with higher purchase rates among more frequent recent purchasers and lower purchase rates among customer-months with more recent late deliveries.

### Statistical testing

The solution reports chi-square tests for categorical feature groups and Mann–Whitney U tests for continuous feature distributions. Examples:

| Test | p-value | Effect size / note |
|---|---:|---|
| `orders_3m` groups vs purchased (Chi-square) | 3.92 × 10⁻¹⁸⁶ | Cramér's V = 0.116 |
| `late_deliveries_3m` groups vs purchased (Chi-square) | 1.78 × 10⁻⁹⁸ | Cramér's V = 0.084 |
| `tickets_3m` groups vs purchased (Chi-square) | 4.81 × 10⁻³⁶ | Cramér's V = 0.050 |
| `sessions_1m` groups vs purchased (Chi-square) | 6.45 × 10⁻²⁸⁰ | Cramér's V = 0.142 |
| `sales_3m` by purchased (Mann–Whitney U) | 6.19 × 10⁻¹⁶⁰ | Rank-based effect size = -0.125 |

**Caution:** repeated customer-month rows from the same customer violate the independence assumption of simple tests. Multiple comparisons can inflate false-positive risk. These are exploratory associations, not causal evidence; effect sizes, cohort sizes, stability, and adjusted model contribution matter as well as p-values.

---

## 11. Logistic regression using maximum likelihood estimation

### Model and fitting procedure

An interpretable logistic regression is fitted with `statsmodels.Logit` using the Newton optimization method, which estimates parameters by maximum likelihood. Training-only preprocessing is used: missing-value medians, feature means, and standard deviations are estimated on training rows and then applied to the holdout rows.

The model uses ten historical signals spanning purchasing, spend, recency, fulfilment, support, engagement, feedback, and category breadth.

### Chronological evaluation

- **Training:** July 2024–September 2025 (63,870 rows).
- **Holdout:** October–December 2025 (15,600 rows).
- **Holdout purchase prevalence:** 41.90%.

### Holdout metrics

| Metric | Result |
|---|---:|
| ROC-AUC | **0.652** |
| Precision at probability threshold 0.5 | 0.647 |
| Recall at probability threshold 0.5 | 0.203 |
| True negatives | 8,342 |
| False positives | 721 |
| False negatives | 5,213 |
| True positives | 1,324 |
| Likelihood-ratio statistic | 3,768.25 |
| Likelihood-ratio p-value | approximately 0 (machine precision) |

The ROC-AUC indicates moderate discrimination on the later unseen months. At the conventional 0.5 threshold, precision is higher than recall; many eventual buyers are not identified at that threshold. Threshold-based classification is not necessarily the best operational use when staff capacity is fixed.

### Coefficient interpretation

Coefficients are on standardized feature units. Selected estimates:

| Feature | Coefficient | Odds ratio per scaled unit | Interpretation in the fitted model |
|---|---:|---:|---|
| `orders_3m` | +0.312 | 1.367 | Positive adjusted association with purchase |
| `late_deliveries_3m` | -0.359 | 0.698 | Negative adjusted association with purchase |
| `tickets_3m` | -0.133 | 0.875 | Negative adjusted association with purchase |
| `sessions_1m` | +0.264 | 1.302 | Positive adjusted association with purchase |
| `category_breadth_6m` | +0.161 | 1.174 | Positive adjusted association with purchase |
| `days_since_last_purchase` | -0.035 | 0.965 | Negative adjusted association with purchase |

These are adjusted associations, not causal effects. The coefficient table with standard errors, Wald statistics, and p-values is `solution/logit_coefficients.csv`.

### Capacity-oriented top-900 comparison

Across the three pooled holdout months, the 900 lowest predicted-purchase-probability customer-months per month represent 2,700 selected customer-months:

| Ranking approach | Selected holdout customer-months | Subsequent purchase rate |
|---|---:|---:|
| Lowest model-predicted purchase probability | 2,700 | **24.11%** |
| Rule-based service-risk baseline | 2,700 | **36.19%** |

The model's low-propensity group has a lower observed purchase rate than the rule-selected group in this retrospective comparison. This does not prove that contacting the model-selected group will generate more incremental purchases or that the model is a better intervention policy. The result is a ranking comparison only and should be interpreted with the selection process and operational context in mind.

---

## 12. Business recommendation and limitations

### Recommendation

Treat the offline model as a **decision-support ranking**, not an automatic instruction to contact customers. If MarketLane proceeds, the score should be combined with service severity, mandatory review rules, and human judgement. The top-900 comparison can inform a pilot design, but it is not sufficient evidence to replace the existing process.

### Limitations

1. The dataset is synthetic; performance may not transfer to real customer behaviour or operating conditions.
2. The model predicts purchase propensity, not the causal benefit of service recovery.
3. Contacted and non-contacted customers differ because outreach is selected operationally; observed purchase differences are confounded.
4. Repeated customer-months and multiple statistical tests can overstate the precision of exploratory significance tests.
5. The holdout covers only October–December 2025; additional time periods and real-world validation would be needed.
6. The assignment scope ends at offline fitting, interpretation, and evaluation. No API integration, live scoring, dashboard, PSI/CSI, or deployment is included.

### Next evidence needed before operational rollout

A randomized controlled outreach experiment should compare eligible customers assigned to contact versus no-contact (subject to appropriate service obligations and safeguards). This would help estimate incremental impact, identify which customers benefit from intervention, and evaluate cost per incremental delivered purchase. Until then, the model should remain an offline analytical aid.

---

## 13. Deliverables and output files

The completed assignment package contains the reproducible notebook, Python pipeline, original source data, prepared customer-month panel, and supporting outputs.

| Output file | Contents |
|---|---|
| `MarketLane_Completed_Assignment.ipynb` | Full notebook, organized in the assignment's 11-step sequence |
| `analysis_pipeline.py` | Reproducible Python analysis pipeline |
| `solution/customer_month_features.csv` | Customer-month modelling dataset, targets, historical features, and split indicator |
| `solution/feature_dictionary.csv` | Feature definitions and point-in-time availability rules |
| `solution/ER_DIAGRAM.md` | Entity-relationship diagram |
| `solution/table_inventory.csv` | Source table inventory and data-quality counts |
| `solution/data_quality_checks.json` | Key integrity and deduplication checks |
| `solution/monthly_order_status.csv` | Monthly order counts by final status |
| `solution/monthly_sales.csv` | Delivered orders and merchandise sales by month |
| `solution/nov_dec_transition.csv` | November–December 2024 buyer transition counts |
| `solution/customer_journey.csv` | Chronological synthetic customer event trace |
| `solution/outreach_monthly.csv` | Monthly outreach attempts, customer coverage, cost, and capacity utilization |
| `solution/outreach_reasons.csv` | Outreach counts by reason |
| `solution/hypothesis_register.csv` | Business hypotheses and proposed tests |
| `solution/cohort_tables.csv` | Purchase outcomes by historical feature cohorts |
| `solution/statistical_tests.csv` | Exploratory statistical test results |
| `solution/logit_coefficients.csv` | Logistic regression coefficients and inference statistics |
| `solution/model_metrics.json` | Holdout metrics, likelihood-ratio test, and top-900 comparison |
| `solution/holdout_predictions.csv` | Holdout predicted probabilities and outcomes |
| `solution/holdout_score_bands.csv` | Holdout performance by score band |
| `solution/eda_*.png` | EDA plots for sales, order status, and outreach |
| `solution/holdout_bands.png` | Holdout score-band visualization |
| `solution/BUSINESS_SUMMARY.md` / `.pdf` | Concise executive summary |

---

## 14. Final conclusion

The assignment constructs a leakage-aware customer-month dataset from ten relational source tables, investigates customer purchasing and service experiences, compares a transparent service-risk baseline, and fits an interpretable logistic regression using maximum likelihood estimation. The model achieves a holdout ROC-AUC of **0.652** on October–December 2025. Recent purchase frequency and app engagement are positively associated with subsequent purchase, while recent late deliveries and support tickets show negative adjusted associations in the fitted model.

The results support further controlled evaluation, not a claim of causal outreach effectiveness. MarketLane should use the analysis to design a measured pilot and should not treat the offline propensity score as proof of who will respond to a service-recovery contact.
