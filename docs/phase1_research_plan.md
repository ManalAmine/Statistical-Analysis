# Phase 1 - Research Design and Dataset Assessment

## 1. Decision and refined title

The project is feasible and well aligned with the course requirements. The dataset is large, contains a binary cancellation outcome, and supports hypothesis tests, a meaningful ANOVA, and multivariable logistic regression.

Recommended title:

**The Early Booking Paradox: How Booking Lead Time Is Associated with Hotel Cancellation Risk**

Subtitle:

**A Statistical Study Using Hypothesis Testing, ANOVA, and Multivariable Logistic Regression**

"Associated with" is intentionally used instead of "causes" or "drives." These are observational booking records, so the analysis can estimate associations but cannot establish causality. The word "paradox" is acceptable as a motivating phrase: early booking may appear desirable operationally, yet the preliminary data show higher cancellation rates at longer lead times. It should not be treated as a proven paradox before the formal analysis.

## 2. What the supplied documents require

The final-project instructions require a real question, a public real-world dataset, justified preprocessing, meaningful EDA, appropriate statistical models, diagnostics, interpretation, reproducible Google Colab code, and a structured PDF report. The grading rubric places the greatest weight on statistical correctness, preprocessing/EDA, modeling, and interpretation.

The proposal instructions require one page covering: importance, specific research questions, course relevance, project plan, expected outputs, sources, and tools.

The sample report demonstrates the expected narrative flow: question and context, data source, preprocessing, focused EDA, formal tests, regression, robustness checks, limitations, conclusion, and references. Its specific methods and claims should not be copied. This project needs stronger assumption checks, effect sizes, confidence intervals, and careful treatment of timing and repeated observations.

## 3. Dataset provenance

The records originate from the public **Hotel Booking Demand** datasets described by Nuno Antonio, Ana de Almeida, and Luis Nunes. The authors extracted booking records from the property-management systems of one resort hotel in the Algarve and one city hotel in Lisbon, Portugal. The bookings were due to arrive between July 1, 2015 and August 31, 2017. The original source contains 40,060 resort-hotel observations and 79,330 city-hotel observations. The peer-reviewed data article is:

Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief, 22*, 41-49. https://doi.org/10.1016/j.dib.2018.11.126

The original article describes two separate datasets with 31 variables each. A widely distributed combined version adds the `hotel` identifier, producing 119,390 rows and 32 columns. The uploaded `data.csv` has the same 119,390 observations but only 24 columns. It omits eight fields found in the common combined version:

- `arrival_date_year`
- `market_segment`
- `distribution_channel`
- `agent`
- `company`
- `customer_type`
- `reservation_status`
- `reservation_status_date`

Therefore, the uploaded file is a reduced derivative, not the complete original dataset. Its exact transformation history cannot be established from the CSV alone. The removed status fields would have leaked the outcome and should not be predictors anyway. However, the missing year field prevents construction of an exact arrival date and analysis of annual trends.

Primary source: https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content

## 4. Verified dataset findings

The supplied CSV contains:

- 119,390 rows and 24 original variables.
- 44,224 canceled bookings (37.04%).
- 75,166 non-canceled bookings (62.96%).
- 4 missing `children` values.
- 488 missing `country` values.
- 32,499 rows identical to an earlier row across all 24 supplied columns.
- Lead time from 0 to 737 days, with mean 104.0 and median 69 days, confirming strong right skew.
- ADR from -6.38 to 5,400, including 1 negative value, 1,959 zero values, and one exceptionally large value of 5,400.
- 715 zero-night bookings and 180 zero-guest bookings.
- 12 records with more than 10 adults; all 12 are canceled.

The identical rows are analytically important. Keeping all records gives a 37.04% cancellation rate; retaining only one copy of each supplied row pattern gives 27.31%. Repeated patterns are much more common among canceled records, and some occur 100 or more times. These may represent legitimate group/block bookings or records that differed on the eight omitted columns. Because there is no booking ID, automatic deletion would be unjustified.

Preliminary descriptive evidence supports the main question:

| Lead-time group | Bookings | Cancellation rate |
|---|---:|---:|
| 0-7 days | 19,746 | 9.63% |
| 8-30 days | 18,960 | 27.86% |
| 31-90 days | 29,553 | 37.70% |
| 91-180 days | 26,439 | 44.71% |
| 181-365 days | 21,544 | 55.45% |
| 366+ days | 3,148 | 67.66% |

Canceled bookings have mean lead time 144.85 days and median 113 days; non-canceled bookings have mean 79.98 days and median 45 days. These are descriptive results, not yet adjusted estimates.

Other preliminary rates are also relevant:

- City Hotel: 41.73% canceled; Resort Hotel: 27.76%.
- New/non-repeated guests: 37.79%; repeated guests: 14.49%.
- No Deposit: 28.38%; Non Refund: 99.36%; Refundable: 22.22%.

The non-refundable result must not be interpreted causally. It is nearly separated from the outcome and is heavily represented in repeated row patterns.

## 5. Data dictionary and analytical role

| Variable | Supplied type | Meaning | Planned role / caution |
|---|---|---|---|
| `hotel` | object | City or resort hotel | Main covariate and lead-time interaction |
| `is_canceled` | integer | 1 canceled, 0 not canceled | Binary outcome |
| `lead_time` | integer | Days from booking entry to planned arrival | Primary exposure; inspect nonlinearity and use `log1p` or splines if justified |
| `arrival_date_month` | object | Planned arrival month | Seasonality control; month ordering will be set explicitly |
| `arrival_date_week_number` | integer | Planned arrival week | Alternative seasonality variable; avoid using with month in the same model |
| `arrival_date_day_of_month` | integer | Planned arrival day | Limited substantive value; likely exclude |
| `stays_in_weekend_nights` | integer | Weekend nights booked/stayed | Combine with weekday nights as total stay |
| `stays_in_week_nights` | integer | Weekday nights booked/stayed | Combine as total stay; inspect zero-night records |
| `adults` | integer | Number of adults | Guest-composition covariate; inspect extreme values |
| `children` | float | Number of children | Guest composition; 4 missing values |
| `babies` | integer | Number of babies | Guest composition; sparse and extreme values require review |
| `meal` | object | Meal package | Pre-booking characteristic; combine `Undefined` and `SC` only if justified |
| `country` | object | Guest country code | Descriptive only or carefully grouped; 177 levels and 488 missing |
| `is_repeated_guest` | integer | Indicator of prior guest profile | Customer-history covariate |
| `previous_cancellations` | integer | Prior cancellations before current booking | History covariate; skewed, likely indicator plus count sensitivity |
| `previous_bookings_not_canceled` | integer | Prior non-canceled bookings | History covariate; skewed |
| `reserved_room_type` | object | Anonymized room type reserved | Booking characteristic; sparse categories may be combined |
| `assigned_room_type` | object | Room type ultimately assigned | Exclude from primary model because assignment may occur after booking or near arrival |
| `booking_changes` | integer | Amendments until check-in or cancellation | Exclude from primary model: accumulated after initial booking and has outcome-dependent observation time |
| `deposit_type` | object | Deposit status based on recorded payments | Secondary/sensitivity only; timing is before arrival or cancellation and creates serious temporal/selection concerns |
| `days_in_waiting_list` | integer | Days before the booking was confirmed | Secondary only; timing and skew require care |
| `adr` | float | Average daily rate from lodging transactions divided by nights | Pricing covariate after anomaly handling; may reflect later changes |
| `required_car_parking_spaces` | integer | Parking spaces requested | Secondary; request timing may vary |
| `total_of_special_requests` | integer | Number of special requests | Secondary; can accumulate after initial booking |

Engineered variables will be limited to variables that answer a research question:

- `total_nights = stays_in_weekend_nights + stays_in_week_nights`
- `total_guests = adults + children + babies`
- `has_previous_cancellation = previous_cancellations > 0`
- `has_previous_successful_booking = previous_bookings_not_canceled > 0`
- `lead_time_group` for descriptive plots only
- `log_lead_time = log(1 + lead_time)` if diagnostics support it
- a carefully defined ADR transformation/indicator after reviewing zero and extreme values

## 6. Final research questions

### Primary question

1. Is longer booking lead time associated with a higher probability of cancellation, and does the association remain after adjustment for hotel type, seasonality, price, stay/guest composition, room/meal choice, and customer history?

### Supporting questions

2. Do canceled and non-canceled bookings differ meaningfully in lead time?
3. Do cancellation proportions differ between the city and resort hotels?
4. Does hotel type modify the association between lead time and cancellation?
5. Is cancellation associated with repeated-guest status and previous booking history?
6. Do booking horizons differ by arrival month, indicating seasonal variation in how far ahead customers book?
7. How sensitive are the conclusions to repeated row patterns, suspicious ADR values, zero-night/zero-guest records, and variables measured after initial booking?
8. What is the descriptive relationship between deposit type and cancellation, and how does it change when repeated row patterns are handled differently?

Question 8 is explicitly secondary because the source defines deposit type using payments recorded before arrival **or cancellation**, and non-refundable bookings are almost perfectly associated with cancellation in this file.

## 7. Statistical analysis plan

The code should remain direct and readable. No PCA, clustering, random forest, neural network, or automatic feature-selection procedure is needed.

### 7.1 Preprocessing

1. Preserve the raw file and create derived columns in memory.
2. Drop the 4 missing-`children` rows only in analyses requiring that variable, rather than imputing an unsupported value.
3. Treat missing `country` as `Unknown` for descriptive tables; do not mode-impute nationality.
4. Retain repeated rows in the primary analysis. Repeat key results on one copy per 24-column row pattern as a sensitivity analysis.
5. Retain zero-night and zero-guest rows initially, describe them, and run a valid-stay sensitivity analysis excluding them.
6. Treat ADR = -6.38 as invalid for price-adjusted models. Retain zero ADR with a zero-price indicator because it may represent complimentary or package bookings. Investigate ADR = 5,400 and run models with and without extreme ADR observations (for example, above the 99.9th percentile, 326.20), reporting both.
7. Combine sparse categorical levels only when counts or model stability require it, and document the rule before examining coefficient significance.

### 7.2 Focused EDA

- Distribution of lead time overall and by cancellation status.
- Cancellation rates with 95% Wilson intervals across lead-time groups.
- Cancellation rates by hotel, arrival month, repeated-guest status, and deposit type.
- ADR distribution and anomaly table.
- A simple plot of observed cancellation probability against lead time using bins or a smooth curve.
- Correlations only among meaningful numeric variables; do not produce a large decorative heatmap.

### 7.3 Hypothesis tests

Use alpha = 0.05 and report effect sizes and confidence intervals, not only p-values.

- **Lead time by cancellation:** Welch independent-samples t-test for the mean difference, with Hedges' g and a 95% confidence interval. Because lead time is skewed, add a Mann-Whitney test as a robustness check and emphasize the effect estimate/distributions.
- **Hotel type and cancellation:** two-proportion test or 2x2 chi-square test, with risk difference, odds ratio, 95% confidence interval, and Cramer's V.
- **Customer history and cancellation:** chi-square tests for repeated-guest and history indicators, with Holm correction across the related tests.
- **Deposit type and cancellation:** chi-square/Fisher-style sensitivity analysis with Cramer's V, explicitly treated as descriptive and checked for sparse cells and quasi-separation.

Independence is the weakest assumption because a booking identifier and group identifier are absent. This limitation must be stated, and repeated-pattern sensitivity results will show how much it matters.

### 7.4 ANOVA

Use a one-way ANOVA to answer a real continuous-outcome question: **does booking lead time differ across arrival months?** Analyze `log1p(lead_time)` to reduce skew, inspect residuals and group variances, and use Welch's ANOVA or a Kruskal-Wallis sensitivity analysis if ordinary ANOVA assumptions remain poor. Report an effect size and only run adjusted post-hoc comparisons if the global result is meaningful.

This avoids the invalid practice of applying ANOVA directly to the binary cancellation outcome.

### 7.5 Logistic regression sequence

Outcome: `is_canceled`.

- **Model 1:** lead time only, with the functional form selected from diagnostics.
- **Model 2:** add hotel, arrival month, total nights, total guests/guest composition, meal, reserved room type, and ADR treatment.
- **Model 3:** add repeated-guest status and previous booking-history measures.
- **Model 4:** add the lead-time x hotel interaction.

Primary models will exclude `assigned_room_type`, `booking_changes`, `deposit_type`, `days_in_waiting_list`, parking requests, and special requests because they may be measured or updated after the initial booking. Selected variables can be added one group at a time in sensitivity models to demonstrate how conclusions change.

Report coefficients, odds ratios, 95% confidence intervals, p-values, AIC, likelihood-ratio comparisons for nested models, pseudo-R-squared, VIF/generalized collinearity checks, influence diagnostics, and calibration summaries. Predicted probabilities at representative lead times for each hotel will make the interaction interpretable. Odds ratios will not be described as probability ratios.

### 7.6 Robustness checks

- All rows versus one copy per identical 24-column pattern.
- Full sample versus valid stays (`total_nights > 0` and `total_guests > 0`).
- Alternative lead-time forms: raw linear, `log1p`, and a small restricted spline if needed.
- Full ADR range versus exclusion of invalid/extreme ADR records.
- Primary pre-booking model versus a model including deposit and booking-process variables.
- Separate city-hotel and resort-hotel models.

## 8. Main limitations established in Phase 1

- The records describe only two unidentified Portuguese hotels and one historical period, limiting generalizability.
- The uploaded file omits year and several channel/customer variables, leaving residual confounding and preventing annual-trend analysis.
- There is no booking or group identifier, so observation independence cannot be verified.
- Repeated supplied row patterns strongly affect the cancellation rate; they cannot safely be labeled accidental duplicates.
- Several predictors were captured or accumulated near arrival/cancellation rather than strictly at initial booking. This complicates temporal interpretation and can create leakage-like associations.
- ADR and assigned room may change after initial booking.
- The study is observational. Adjusted associations are not causal effects.

## 9. Phase 1 conclusion

The dataset strongly supports the project. The main question is statistically answerable, the title is appropriate after a small wording refinement, and the increasing descriptive cancellation gradient across lead-time groups makes the topic coherent. The most defensible project will center on lead time, use hotel type as both a confounder and effect modifier, keep potentially post-booking variables out of the primary model, and make repeated-row sensitivity analysis a central part of the results.

The next phase should produce the required one-page proposal from this plan. The full Colab notebook and final report should wait until after proposal feedback, as requested in the supplied instructions.
