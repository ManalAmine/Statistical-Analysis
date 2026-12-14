# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The Early Booking Paradox
# ## A Statistical Investigation of Hotel Booking Cancellations
#
# ## Introduction
#
# Hotel cancellations create uncertainty in staffing, room allocation, and revenue
# planning. This project investigates whether longer booking lead time is associated
# with a higher cancellation risk, even after accounting for other observed booking
# characteristics.
#
# Earlier research shows why this question has operational value: cancellation
# forecasts can reduce uncertainty in hotel demand and revenue planning (Antonio,
# de Almeida, & Nunes, 2017). The public booking records released by Antonio,
# de Almeida, and Nunes (2019) make it possible to examine the relationship with
# interpretable statistical methods.
#
# **Main research question:** Is longer booking lead time associated with higher
# cancellation risk after adjustment for hotel, arrival month, price, stay length,
# party size, and customer history?
#
# Supporting analyses compare lead time by cancellation status, compare cancellation
# across the two hotels, and examine seasonal differences in booking lead time.

# %% [markdown]
# ## 1. Data Source
#
# The data come from Antonio, de Almeida, and Nunes (2019), *Hotel booking demand
# datasets*. They describe bookings due to arrive between July 2015 and August 2017
# at one resort hotel and one city hotel in Portugal. The dependent variable is
# `is_canceled`; the main explanatory variable is `lead_time`. Strengths include the
# large sample, operational records, two hotel types, and detailed timing and customer-
# history variables. The file contains no unique booking identifier, so identical rows
# cannot automatically be classified as errors.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from IPython.display import display
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.oneway import anova_oneway

DATA_CANDIDATES = (Path("data/data.csv"), Path("../data/data.csv"))
DATA_PATH = next((path for path in DATA_CANDIDATES if path.exists()), None)
if DATA_PATH is None:
    raise FileNotFoundError("Expected the dataset at data/data.csv.")

raw = pd.read_csv(DATA_PATH)

# %%
display(raw.head())
raw.info()

# %% [markdown]
# The uploaded file has 119,390 rows and 24 variables. Its main limitations are that
# it covers only two hotels and contains no booking or customer identifier.

# %% [markdown]
# ## 2. Data Preprocessing
#
# Missingness, identical rows, and suspicious values are inspected before analysis.
# The four rows with missing `children` are deleted rather than assigned an assumed
# value. Missing `country` values are left unchanged because country is not used in
# the analysis. Identical rows are retained because the dataset has no identifier and
# they may represent separate bookings.

# %%
df = raw.copy()
missing_table = pd.DataFrame({
    "missing_count": raw.isna().sum(),
    "missing_percent": 100 * raw.isna().mean(),
})
display(missing_table[missing_table["missing_count"] > 0].round(3))
df = df.dropna(subset=["children"]).copy()

# %%
duplicate_comparison = pd.DataFrame({
    "Dataset": ["All rows", "After removing identical rows"],
    "Rows": [len(raw), len(raw.drop_duplicates())],
    "Cancellation rate": [raw["is_canceled"].mean(),
                          raw.drop_duplicates()["is_canceled"].mean()],
})
display(duplicate_comparison.round(3))

# %%
df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
df["total_guests"] = df["adults"] + df["children"] + df["babies"]
df["has_previous_cancellation"] = (df["previous_cancellations"] > 0).astype(int)
df["has_previous_success"] = (df["previous_bookings_not_canceled"] > 0).astype(int)

feature_example = df[[
    "stays_in_weekend_nights", "stays_in_week_nights", "total_nights",
    "adults", "children", "babies", "total_guests"
]].head(3)
display(feature_example)

suspicious = pd.DataFrame({
    "Check": ["Negative ADR", "Zero ADR", "Zero-night booking", "Zero-guest booking"],
    "Count": [df["adr"].lt(0).sum(), df["adr"].eq(0).sum(),
              df["total_nights"].eq(0).sum(), df["total_guests"].eq(0).sum()],
})
display(suspicious)

# Remove the single negative ADR observation with uncertain meaning; retain other
# unusual observations.
df = df.loc[df["adr"] >= 0].copy()
month_order = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]
df["arrival_date_month"] = pd.Categorical(
    df["arrival_date_month"], categories=month_order, ordered=True
)
df["cancellation_status"] = df["is_canceled"].map({0: "Not canceled", 1: "Canceled"})
lead_edges = [-1, 7, 30, 90, 180, 365, float("inf")]
lead_labels = ["0-7", "8-30", "31-90", "91-180", "181-365", "366+"]
df["lead_time_group"] = pd.cut(df["lead_time"], bins=lead_edges, labels=lead_labels)

# %%
outlier_rows = []
for variable in ["lead_time", "adr", "total_nights"]:
    q1, q3 = df[variable].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_rows.append({
        "Variable": variable, "Lower bound": lower, "Upper bound": upper,
        "Outlier count": int(((df[variable] < lower) | (df[variable] > upper)).sum()),
    })
display(pd.DataFrame(outlier_rows).round(2))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(x=df["lead_time"], ax=axes[0], color="#6EA6C1")
axes[0].set_title("Lead-Time Outliers")
sns.boxplot(x=df["adr"], ax=axes[1], color="#6EA6C1")
axes[1].set_title("ADR Outliers")
plt.tight_layout()
plt.show()

display(pd.DataFrame({
    "Before/after example": ["Before preprocessing", "After preprocessing"],
    "Rows": [len(raw), len(df)],
    "Missing children": [int(raw["children"].isna().sum()),
                         int(df["children"].isna().sum())],
    "Minimum ADR": [raw["adr"].min(), df["adr"].min()],
}))

# %% [markdown]
# The IQR rule identifies unusual observations, but these are not automatically errors,
# so they remain: 3,005 lead-time, 3,793 ADR, and 5,256 total-night values are
# flagged. `total_guests` is excluded because its IQR is zero. The regressions use
# original `lead_time` and `adr`, so their coefficients retain a direct unit-based
# interpretation.
#
# The before-and-after table records the main transformation: four incomplete
# `children` rows and one negative-ADR row are removed, leaving 119,385 bookings.
# The three-row example shows how the stay and guest component columns become
# `total_nights` and `total_guests`.
# There are 32,499 identical rows beyond the first. Removing them would reduce the
# cancellation rate from 37.04% to 27.31%; because no identifier proves that those
# records are errors, they remain.

# %% [markdown]
# ## 3. Exploratory Data Analysis
#
# The EDA concentrates on cancellation, lead time, hotel, seasonality, customer
# history, and variables required in the regression.

# %%
analysis_variables = ["is_canceled", "lead_time", "adr", "total_nights",
                      "total_guests", "is_repeated_guest", "previous_cancellations",
                      "previous_bookings_not_canceled"]
display(df[analysis_variables].describe().T.round(2))

cancellation_counts = df["cancellation_status"].value_counts()
cancellation_table = pd.DataFrame({
    "bookings": cancellation_counts,
    "percent": cancellation_counts / len(df) * 100,
})
display(cancellation_table.round(2))

# %%
lead_summary = df.groupby("cancellation_status")["lead_time"].agg(
    ["count", "mean", "median", "std"]
)
display(lead_summary.round(2))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(data=df, x="lead_time", hue="cancellation_status", bins=60,
             stat="density", common_norm=False, element="step", ax=axes[0])
axes[0].set_title("Lead-Time Distribution")
axes[0].set_xlabel("Lead time (days)")
sns.boxplot(data=df, x="cancellation_status", y="lead_time", showfliers=False,
            color="#6EA6C1", ax=axes[1])
axes[1].set_title("Lead Time by Cancellation Status")
axes[1].set_xlabel("")
axes[1].set_ylabel("Lead time (days)")
plt.tight_layout()
plt.show()

# %%
lead_rates = df.groupby("lead_time_group", observed=True)["is_canceled"].agg(
    bookings="size", cancellation_rate="mean")
hotel_rates = df.groupby("hotel")["is_canceled"].agg(
    bookings="size", cancellation_rate="mean")
hotel_lead_rates = df.pivot_table(
    index="lead_time_group", columns="hotel", values="is_canceled",
    aggfunc="mean", observed=True)
display(hotel_rates.round(3))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
lead_rates["cancellation_rate"].plot(marker="o", color="#233B50", ax=axes[0])
axes[0].set_title("Cancellation Rate by Lead-Time Group")
axes[0].set_xlabel("Lead time before arrival")
axes[0].set_ylabel("Cancellation rate")
hotel_lead_rates.plot(marker="o", ax=axes[1])
axes[1].set_title("Cancellation Rate by Lead Time and Hotel")
axes[1].set_xlabel("Lead time before arrival")
axes[1].set_ylabel("Cancellation rate")
plt.tight_layout()
plt.show()

# %% [markdown]
# Mean lead time is 144.86 days for canceled bookings and 79.98 days for non-canceled
# bookings. Cancellation rises from 9.62% within one week to 67.66% beyond one year.
# The City Hotel cancellation rate is 41.72%, compared with 27.76% at the Resort Hotel.

# %%
seasonal = df.groupby("arrival_date_month", observed=True).agg(
    bookings=("is_canceled", "size"), cancellation_rate=("is_canceled", "mean"),
    mean_lead_time=("lead_time", "mean"))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
seasonal["cancellation_rate"].plot(kind="bar", color="#336B87", ax=axes[0])
axes[0].set_title("Cancellation Rate by Arrival Month")
axes[0].set_xlabel("")
axes[0].set_ylabel("Cancellation rate")
seasonal["mean_lead_time"].plot(kind="bar", color="#6EA6C1", ax=axes[1])
axes[1].set_title("Mean Lead Time by Arrival Month")
axes[1].set_xlabel("")
axes[1].set_ylabel("Mean lead time (days)")
for axis in axes:
    axis.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()

# %%
correlation_columns = ["is_canceled", "lead_time", "adr", "total_nights",
                       "total_guests", "is_repeated_guest", "previous_cancellations",
                       "previous_bookings_not_canceled"]
correlations = df[correlation_columns].corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(correlations, annot=True, fmt=".2f", cmap="vlag", center=0,
            square=True, ax=ax)
ax.set_title("Spearman Correlation Heatmap")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Statistical Modeling and Analysis
#
# ### 4.1 Hypothesis testing
#
# **Welch t-test**
#
# - H0: canceled and non-canceled bookings have the same mean lead time.
# - H1: their mean lead times are different.
#
# Levene's test checks equal variances. Welch's test is used because it does not require
# equal variances.

# %%
canceled_lead = df.loc[df["is_canceled"] == 1, "lead_time"]
not_canceled_lead = df.loc[df["is_canceled"] == 0, "lead_time"]
levene_stat, levene_p = stats.levene(canceled_lead, not_canceled_lead, center="median")
welch_test = stats.ttest_ind(canceled_lead, not_canceled_lead, equal_var=False)
mean_difference = canceled_lead.mean() - not_canceled_lead.mean()
mean_ci = welch_test.confidence_interval(confidence_level=0.95)
display(pd.DataFrame({
    "Measure": ["Mean difference", "95% CI lower", "95% CI upper",
                "Levene p-value", "Welch t-statistic", "Welch p-value"],
    "Value": [round(mean_difference, 2), round(mean_ci.low, 2),
              round(mean_ci.high, 2),
              "< 0.001" if levene_p < 0.001 else round(levene_p, 3),
              round(welch_test.statistic, 2),
              "< 0.001" if welch_test.pvalue < 0.001 else round(welch_test.pvalue, 3)],
}))

# %% [markdown]
# Levene's test rejects equal variances ($p < .001$). Welch's test also rejects the
# null hypothesis: canceled bookings have a 64.88-day longer mean lead time
# ($t = 99.09$, $p < .001$, 95% CI [63.60, 66.16]).

# %% [markdown]
# **Chi-square test of independence**
#
# - H0: hotel identity and cancellation status are independent.
# - H1: hotel identity and cancellation status are associated.

# %%
hotel_table = pd.crosstab(df["hotel"], df["is_canceled"])
chi2_hotel, p_hotel, dof_hotel, expected_hotel = stats.chi2_contingency(
    hotel_table, correction=False)
display(hotel_table)
display(pd.DataFrame({
    "chi_square": [round(chi2_hotel, 2)],
    "degrees_of_freedom": [dof_hotel],
    "p_value": ["< 0.001" if p_hotel < 0.001 else round(p_hotel, 3)],
    "minimum_expected_count": [round(expected_hotel.min(), 2)],
}))

# %% [markdown]
# The minimum expected count is 14,837.79. The test rejects independence
# ($\chi^2(1) = 2224.34$, $p < .001$): cancellation is higher at the City Hotel.

# %% [markdown]
# ### 4.2 ANOVA: lead time across arrival months
#
# - H0: mean lead time is equal across all arrival months.
# - H1: at least one month has a different mean lead time.
#
# Levene's test checks equal variances. Welch's ANOVA is appropriate when variances and
# group sizes differ.

# %%
month_groups = [group["lead_time"].to_numpy()
                for _, group in df.groupby("arrival_date_month", observed=True)]
levene_month_stat, levene_month_p = stats.levene(*month_groups, center="median")
welch_anova = anova_oneway(month_groups, use_var="unequal")
month_lead_summary = df.groupby("arrival_date_month", observed=True)["lead_time"].agg(
    ["count", "mean", "median", "std"])
display(month_lead_summary.round(2))
display(pd.DataFrame({
    "Test": ["Levene", "Welch ANOVA"],
    "Statistic": [round(levene_month_stat, 2), round(welch_anova.statistic, 2)],
    "df1": [None, round(welch_anova.df[0], 2)],
    "df2": [None, round(welch_anova.df[1], 2)],
    "p_value": ["< 0.001" if levene_month_p < 0.001 else round(levene_month_p, 3),
                "< 0.001" if welch_anova.pvalue < 0.001
                else round(welch_anova.pvalue, 3)],
}))

fig, ax = plt.subplots(figsize=(11, 5))
sns.boxplot(data=df, x="arrival_date_month", y="lead_time", showfliers=False,
            color="#6EA6C1", ax=ax)
ax.set_title("Lead Time by Arrival Month")
ax.set_xlabel("Arrival month")
ax.set_ylabel("Lead time (days, outliers hidden for readability)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()

# %% [markdown]
# Variances differ across months ($p < .001$), so Welch's ANOVA is preferred. It
# rejects equal monthly means ($F(11, 43701.50) = 1216.30$, $p < .001$). Mean lead
# time ranges from 45.31 days in January to 136.68 in September, but no pairwise test
# was performed, so no claim is made about specific month pairs.

# %% [markdown]
# ### 4.3 Logistic regression
#
# Model 1 estimates the unadjusted association between lead time and cancellation.
# Model 2 adjusts for hotel, arrival month, ADR, stay length, party size, and customer
# history. Both models use original units.

# %%
model_1_formula = "is_canceled ~ lead_time"
model_2_formula = (
    "is_canceled ~ lead_time + C(hotel) + C(arrival_date_month) + adr "
    "+ total_nights + total_guests + is_repeated_guest "
    "+ has_previous_cancellation + has_previous_success"
)
model_1 = smf.logit(formula=model_1_formula, data=df).fit(disp=False)
model_2 = smf.logit(formula=model_2_formula, data=df).fit(disp=False)
display(model_1.summary())
display(model_2.summary())

# %%
model_comparison = pd.DataFrame({
    "Model": ["Model 1: lead time", "Model 2: adjusted"],
    "Lead-time coefficient": [model_1.params["lead_time"],
                              model_2.params["lead_time"]],
    "Lead-time p-value": ["< 0.001", "< 0.001"],
    "AIC": [model_1.aic, model_2.aic],
    "McFadden pseudo R-squared": [model_1.prsquared, model_2.prsquared],
})
display(model_comparison.round({
    "Lead-time coefficient": 5,
    "AIC": 2,
    "McFadden pseudo R-squared": 3,
}))

# %% [markdown]
# Lead time is positive in Model 1 ($b = 0.00586$, $p < .001$) and Model 2
# ($b = 0.00543$, $p < .001$). In Model 2, 30 additional days correspond to 1.177
# times the odds of cancellation, holding its stated predictors constant. The adjusted
# model has lower AIC (134,487.46 versus 147,148.96) and higher McFadden pseudo
# R-squared (0.146 versus 0.065); pseudo R-squared is not variance explained.

# %% [markdown]
# ### 4.4 Basic model diagnostic
#
# Observed and Model 2 estimated cancellation rates are compared within lead-time
# groups.

# %%
diagnostic = df[["lead_time_group", "is_canceled"]].copy()
diagnostic["estimated_probability"] = model_2.predict(df)
diagnostic_table = diagnostic.groupby("lead_time_group", observed=True).agg(
    bookings=("is_canceled", "size"), observed_rate=("is_canceled", "mean"),
    estimated_rate=("estimated_probability", "mean"))

fig, ax = plt.subplots(figsize=(8, 5))
diagnostic_table[["observed_rate", "estimated_rate"]].plot(marker="o", ax=ax)
ax.set_title("Observed and Estimated Cancellation Rates")
ax.set_xlabel("Lead-time group")
ax.set_ylabel("Cancellation rate")
ax.legend(["Observed", "Model 2 estimated"])
plt.tight_layout()
plt.show()

# %% [markdown]
# Estimated rates follow the main upward pattern, but the fit is weak at the extremes.
# For 0-7 days the model estimates 20.55% cancellation while only 9.62% is observed;
# it also estimates 74.14% beyond one year versus 67.66% observed. Since the same data
# fit and assess the model, this is an in-sample diagnostic rather than validation.

# %% [markdown]
# ## 5. Interpretation and Discussion
#
# The 64.88-day mean difference, the positive adjusted lead-time coefficient, and the
# grouped rates provide consistent evidence that earlier bookings carry higher observed
# cancellation risk. The association remains after adjustment for hotel, month, ADR,
# stay length, party size, and customer history. Seasonal and customer-history patterns
# are substantial, but they remain observational rather than causal.
#
# The data contain only two hotels and are observational, so causal conclusions are not
# possible. Important explanations such as customer purpose and competitor prices are
# unavailable. Independence cannot be verified because there is no booking or customer
# identifier, and identical observations cannot reliably be labeled erroneous. Some
# fields may have been updated after reservation. The influence of identical
# observations on the regression estimates was not formally assessed. The simple
# logistic specification may also miss nonlinear or dependent relationships.
# Future work could validate the same two model specifications on bookings from other
# hotels or later periods and collect customer-purpose and cancellation-policy fields.

# %% [markdown]
# ## 6. Conclusion
#
# Longer lead time is consistently associated with a higher likelihood of cancellation.
# The relationship remains significant in the adjusted logistic model, answering the
# main question. Hotels may consider lead time together with season and customer history
# when planning capacity, but the results do not prove that early booking causes
# cancellation.

# %% [markdown]
# ## 7. References
#
# Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets.
# *Data in Brief, 22*, 41-49. https://doi.org/10.1016/j.dib.2018.11.126
#
# Antonio, N., de Almeida, A., & Nunes, L. (2017). Predicting hotel booking
# cancellations to decrease uncertainty and increase revenue. *Tourism & Management
# Studies, 13*(2), 25-39. https://doi.org/10.18089/tms.2017.13203
#
# Course materials: Unit 5; Final Project Guidelines; Sample Final Project; Proposal
# for Final Project.
