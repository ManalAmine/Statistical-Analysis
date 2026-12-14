# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.4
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
# datasets*. They describe bookings at one resort hotel and one city hotel in Portugal.
# The dependent variable is `is_canceled`; the main explanatory variable is
# `lead_time`. The file contains no unique booking identifier, so identical rows cannot
# automatically be classified as errors.

# %%
from pathlib import Path
import warnings

import matplotlib
try:
    get_ipython()
except NameError:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.oneway import anova_oneway

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive.*")
DATA_PATH = Path("data.csv")
FIGURE_DIR = Path("outputs/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
ALPHA = 0.05
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

if not DATA_PATH.exists():
    raise FileNotFoundError("Upload data.csv beside the notebook before running it.")
raw = pd.read_csv(DATA_PATH)

# %%
display(raw.head())
raw.info()
print("Dataset shape:", raw.shape)
display(raw.describe().T)

# %% [markdown]
# The uploaded file has 119,390 rows and 24 variables. It is suitable because it is
# large, public, and contains cancellation status together with timing, hotel, stay,
# price, and customer-history variables. Its main limitations are that it covers only
# two hotels and contains no booking or customer identifier.

# %% [markdown]
# ## 2. Data Preprocessing
#
# Missingness, identical rows, and suspicious values are inspected before analysis.
# Country is used descriptively, so missing countries are labeled `Unknown`. The four
# missing `children` values are replaced by zero. Identical rows are retained because
# the dataset has no identifier and they may represent separate bookings.

# %%
df = raw.copy()
missing_table = pd.DataFrame({
    "missing_count": raw.isna().sum(),
    "missing_percent": 100 * raw.isna().mean(),
})
display(missing_table[missing_table["missing_count"] > 0])

missing_by_group = (
    raw.assign(country_missing=raw["country"].isna(),
               children_missing=raw["children"].isna())
    .groupby(["hotel", "is_canceled"])[["country_missing", "children_missing"]]
    .mean().mul(100).round(2)
)
display(missing_by_group)
df["country"] = df["country"].fillna("Unknown")
df["children"] = df["children"].fillna(0)

# %%
duplicate_comparison = pd.DataFrame({
    "Dataset": ["All rows", "After removing identical rows"],
    "Rows": [len(raw), len(raw.drop_duplicates())],
    "Cancellation rate": [raw["is_canceled"].mean(),
                          raw.drop_duplicates()["is_canceled"].mean()],
})
display(duplicate_comparison)
print("Identical rows beyond the first:", raw.duplicated().sum())

# %%
df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
df["total_guests"] = df["adults"] + df["children"] + df["babies"]
df["has_previous_cancellation"] = (df["previous_cancellations"] > 0).astype(int)
df["has_previous_success"] = (df["previous_bookings_not_canceled"] > 0).astype(int)

suspicious = pd.DataFrame({
    "Check": ["Negative ADR", "Zero ADR", "Zero-night booking", "Zero-guest booking"],
    "Count": [df["adr"].lt(0).sum(), df["adr"].eq(0).sum(),
              df["total_nights"].eq(0).sum(), df["total_guests"].eq(0).sum()],
})
display(suspicious)
display(raw.loc[raw["adr"] < 0, ["hotel", "is_canceled", "lead_time", "adr"]])

# Remove the single impossible negative price; retain other unusual observations.
df = df.loc[df["adr"] >= 0].copy()
month_order = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]
df["arrival_date_month"] = pd.Categorical(
    df["arrival_date_month"], categories=month_order, ordered=True
)
df["cancellation_status"] = df["is_canceled"].map({0: "Not canceled", 1: "Canceled"})
lead_edges = [-1, 7, 30, 90, 180, 365, np.inf]
lead_labels = ["0-7", "8-30", "31-90", "91-180", "181-365", "366+"]
df["lead_time_group"] = pd.cut(df["lead_time"], bins=lead_edges, labels=lead_labels)

# %%
outlier_rows = []
for variable in ["lead_time", "adr", "total_nights", "total_guests"]:
    q1, q3 = df[variable].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_rows.append({
        "Variable": variable, "Lower bound": lower, "Upper bound": upper,
        "Outlier count": int(((df[variable] < lower) | (df[variable] > upper)).sum()),
    })
display(pd.DataFrame(outlier_rows))

df["log_lead_time"] = np.log(df["lead_time"] + 1)
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
sns.boxplot(x=df["lead_time"], ax=axes[0, 0], color="#6EA6C1")
axes[0, 0].set_title("Lead-Time Outliers")
sns.boxplot(x=df["adr"], ax=axes[0, 1], color="#6EA6C1")
axes[0, 1].set_title("ADR Outliers")
sns.histplot(df["lead_time"], bins=50, ax=axes[1, 0], color="#336B87")
axes[1, 0].set_title("Original Lead Time")
sns.histplot(df["log_lead_time"], bins=50, ax=axes[1, 1], color="#336B87")
axes[1, 1].set_title("log(Lead Time + 1)")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "01_preprocessing.png")
plt.show()

display(pd.DataFrame({
    "Stage": ["Original data", "Clean analysis data"],
    "Rows": [len(raw), len(df)],
    "Missing values": [int(raw.isna().sum().sum()), int(df.isna().sum().sum())],
    "Minimum ADR": [raw["adr"].min(), df["adr"].min()],
}))

# %% [markdown]
# The IQR rule identifies unusual observations, but these are not automatically errors,
# so they remain. The log transformation reduces lead-time skew and demonstrates a
# Unit 5 method. The regressions below deliberately use original `lead_time` and `adr`
# so their coefficients retain a direct unit-based interpretation.

# %% [markdown]
# ## 3. Exploratory Data Analysis
#
# The EDA concentrates on cancellation, lead time, hotel, seasonality, customer
# history, deposit type, and variables required in the regression.

# %%
analysis_variables = ["is_canceled", "lead_time", "adr", "total_nights",
                      "total_guests", "is_repeated_guest", "previous_cancellations",
                      "previous_bookings_not_canceled"]
display(df[analysis_variables].describe().T)

cancellation_table = pd.concat([
    df["cancellation_status"].value_counts().rename("bookings"),
    df["cancellation_status"].value_counts(normalize=True).mul(100).rename("percent"),
], axis=1)
display(cancellation_table)
fig, ax = plt.subplots(figsize=(7, 4))
sns.countplot(data=df, x="cancellation_status", color="#336B87", ax=ax)
ax.set_title("Distribution of Cancellation Status")
ax.set_xlabel("")
ax.set_ylabel("Number of bookings")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "02_cancellation_status.png")
plt.show()

# %%
lead_summary = df.groupby("cancellation_status")["lead_time"].agg(
    ["count", "mean", "median", "std"]
)
display(lead_summary)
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
plt.savefig(FIGURE_DIR / "03_lead_time_by_status.png")
plt.show()

# %%
lead_rates = df.groupby("lead_time_group", observed=True)["is_canceled"].agg(
    bookings="size", cancellation_rate="mean")
hotel_rates = df.groupby("hotel")["is_canceled"].agg(
    bookings="size", cancellation_rate="mean")
hotel_lead_rates = df.pivot_table(
    index="lead_time_group", columns="hotel", values="is_canceled",
    aggfunc="mean", observed=True)
display(lead_rates)
display(hotel_rates)
display(hotel_lead_rates)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
lead_rates["cancellation_rate"].plot(marker="o", color="#233B50", ax=axes[0])
axes[0].set_title("Cancellation Rate by Lead-Time Group")
axes[0].set_xlabel("Lead time before arrival")
axes[0].set_ylabel("Cancellation rate")
hotel_lead_rates.plot(marker="o", ax=axes[1])
axes[1].set_title("Cancellation Rate by Lead Time and Hotel")
axes[1].set_xlabel("Lead time before arrival")
axes[1].set_ylabel("Cancellation rate")
for axis in axes:
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
plt.tight_layout()
plt.savefig(FIGURE_DIR / "04_lead_time_rates.png")
plt.show()

# %% [markdown]
# Canceled bookings have longer lead times than non-canceled bookings. Cancellation
# rises from about 10% for bookings made within one week to about 68% for bookings made
# more than one year ahead. The City Hotel also has a higher cancellation rate than the
# Resort Hotel.

# %%
seasonal = df.groupby("arrival_date_month", observed=True).agg(
    bookings=("is_canceled", "size"), cancellation_rate=("is_canceled", "mean"),
    mean_lead_time=("lead_time", "mean"))
display(seasonal)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
seasonal["bookings"].plot(kind="bar", color="#336B87", ax=axes[0])
axes[0].set_title("Bookings by Arrival Month")
axes[0].set_xlabel("")
axes[0].set_ylabel("Number of bookings")
seasonal["mean_lead_time"].plot(kind="bar", color="#6EA6C1", ax=axes[1])
axes[1].set_title("Mean Lead Time by Arrival Month")
axes[1].set_xlabel("")
axes[1].set_ylabel("Mean lead time (days)")
for axis in axes:
    axis.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "05_seasonal_patterns.png")
plt.show()

# %%
history_rates = pd.concat({
    variable: df.groupby(variable)["is_canceled"].agg(
        bookings="size", cancellation_rate="mean")
    for variable in ["is_repeated_guest", "has_previous_cancellation",
                     "has_previous_success"]
}, names=["history_variable", "value"])
deposit_rates = df.groupby("deposit_type")["is_canceled"].agg(
    bookings="size", cancellation_rate="mean")
adr_summary = df.groupby("cancellation_status")["adr"].agg(
    ["count", "mean", "median", "std"])
display(history_rates)
display(deposit_rates)
display(adr_summary)

# %% [markdown]
# Repeated guests and guests with previous successful bookings have lower observed
# cancellation rates. Previous cancellations show the opposite pattern. The nearly
# 100% cancellation rate for non-refundable deposits is an interesting anomaly, but
# deposit information may have been updated after booking and is excluded from the
# regression. ADR differs between groups and is retained as a control.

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
plt.savefig(FIGURE_DIR / "06_correlation_heatmap.png")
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
t_stat, t_p = stats.ttest_ind(canceled_lead, not_canceled_lead, equal_var=False)

mean_difference = canceled_lead.mean() - not_canceled_lead.mean()
se_difference = np.sqrt(canceled_lead.var(ddof=1) / len(canceled_lead)
                        + not_canceled_lead.var(ddof=1) / len(not_canceled_lead))
welch_df = (
    canceled_lead.var(ddof=1) / len(canceled_lead)
    + not_canceled_lead.var(ddof=1) / len(not_canceled_lead)
) ** 2 / (
    (canceled_lead.var(ddof=1) / len(canceled_lead)) ** 2 / (len(canceled_lead) - 1)
    + (not_canceled_lead.var(ddof=1) / len(not_canceled_lead)) ** 2
    / (len(not_canceled_lead) - 1)
)
t_critical = stats.t.ppf(1 - ALPHA / 2, welch_df)
mean_ci = (mean_difference - t_critical * se_difference,
           mean_difference + t_critical * se_difference)
display(pd.DataFrame({
    "Measure": ["Canceled mean", "Not-canceled mean", "Mean difference",
                "95% CI lower", "95% CI upper", "Levene p-value",
                "Welch t-statistic", "Welch p-value"],
    "Value": [canceled_lead.mean(), not_canceled_lead.mean(), mean_difference,
              mean_ci[0], mean_ci[1], levene_p, t_stat, t_p],
}))

# %% [markdown]
# Levene's test rejects equal variances, supporting Welch's test. The null hypothesis
# is rejected: canceled bookings are made about 65 days earlier on average, with a
# confidence interval that excludes zero. This is association, not causation.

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
    "chi_square": [chi2_hotel], "degrees_of_freedom": [dof_hotel],
    "p_value": [p_hotel], "minimum_expected_count": [expected_hotel.min()],
}))
display(hotel_rates)

# %% [markdown]
# All expected counts exceed five. The test rejects independence: cancellation is
# higher at the City Hotel. This unadjusted comparison does not show causation.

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
display(month_lead_summary)
display(pd.DataFrame({
    "Test": ["Levene", "Welch ANOVA"],
    "Statistic": [levene_month_stat, welch_anova.statistic],
    "Degrees of freedom": ["-", str(tuple(round(x, 2) for x in welch_anova.df))],
    "p_value": [levene_month_p, welch_anova.pvalue],
}))

fig, ax = plt.subplots(figsize=(11, 5))
sns.boxplot(data=df, x="arrival_date_month", y="lead_time", showfliers=False,
            color="#6EA6C1", ax=ax)
ax.set_title("Lead Time by Arrival Month")
ax.set_xlabel("Arrival month")
ax.set_ylabel("Lead time (days, outliers hidden for readability)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "07_anova_month.png")
plt.show()

# %% [markdown]
# Variances differ across months, so Welch's ANOVA is preferred. The test rejects the
# null hypothesis and shows that mean booking lead time is not equal across all months.
# No pairwise test was performed, so no claim is made about specific month pairs.

# %% [markdown]
# ### 4.3 Logistic regression
#
# Model 1 estimates the unadjusted association between lead time and cancellation.
# Model 2 adjusts for hotel, arrival month, ADR, stay length, party size, and customer
# history. Both models use original units, not the log-transformed demonstration above.

# %%
model_1_formula = "is_canceled ~ lead_time"
model_2_formula = (
    "is_canceled ~ lead_time + C(hotel) + C(arrival_date_month) + adr "
    "+ total_nights + total_guests + is_repeated_guest "
    "+ has_previous_cancellation + has_previous_success"
)
model_1 = smf.glm(formula=model_1_formula, data=df,
                  family=sm.families.Binomial()).fit()
model_2 = smf.glm(formula=model_2_formula, data=df,
                  family=sm.families.Binomial()).fit()
print(model_1.summary())
print(model_2.summary())

# %%
model_comparison = pd.DataFrame({
    "Model": ["Model 1: lead time", "Model 2: adjusted"],
    "N": [int(model_1.nobs), int(model_2.nobs)],
    "AIC": [model_1.aic, model_2.aic],
    "McFadden pseudo R-squared": [1 - model_1.llf / model_1.llnull,
                                    1 - model_2.llf / model_2.llnull],
})
display(model_comparison)

lead_results = []
for name, model in [("Model 1", model_1), ("Model 2", model_2)]:
    beta = model.params["lead_time"]
    ci_low, ci_high = model.conf_int().loc["lead_time"]
    lead_results.append({
        "Model": name, "Lead-time coefficient": beta,
        "p_value": model.pvalues["lead_time"],
        "Odds ratio for 30 more days": np.exp(30 * beta),
        "OR CI lower": np.exp(30 * ci_low), "OR CI upper": np.exp(30 * ci_high),
    })
lead_results = pd.DataFrame(lead_results).set_index("Model")
display(lead_results)

history_terms = ["is_repeated_guest", "has_previous_cancellation",
                 "has_previous_success"]
history_effects = pd.DataFrame({
    "coefficient": model_2.params[history_terms],
    "odds_ratio": np.exp(model_2.params[history_terms]),
    "p_value": model_2.pvalues[history_terms],
})
display(history_effects)

# %% [markdown]
# Lead time is positive and significant in both models. In Model 2, 30 additional days
# are associated with higher odds of cancellation while included variables are held
# constant. The coefficient is a change in log-odds, not a direct probability change.
# Previous cancellation is associated with higher odds, while repeat-guest and previous-
# success indicators are associated with lower odds. Model 2 has lower AIC and higher
# McFadden pseudo R-squared, but pseudo R-squared is not variance explained.

# %% [markdown]
# ### 4.4 Basic model diagnostic
#
# Observed and Model 2 estimated cancellation rates are compared within the lead-time
# groups. This is an in-sample diagnostic, not performance on new data.

# %%
diagnostic = df[["lead_time_group", "is_canceled"]].copy()
diagnostic["estimated_probability"] = model_2.predict(df)
diagnostic_table = diagnostic.groupby("lead_time_group", observed=True).agg(
    bookings=("is_canceled", "size"), observed_rate=("is_canceled", "mean"),
    estimated_rate=("estimated_probability", "mean"))
display(diagnostic_table)

fig, ax = plt.subplots(figsize=(8, 5))
diagnostic_table[["observed_rate", "estimated_rate"]].plot(marker="o", ax=ax)
ax.set_title("Observed and Estimated Cancellation Rates")
ax.set_xlabel("Lead-time group")
ax.set_ylabel("Cancellation rate")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.legend(["Observed", "Model 2 estimated"])
plt.tight_layout()
plt.savefig(FIGURE_DIR / "08_model_diagnostic.png")
plt.show()

# %% [markdown]
# Estimated rates follow the main upward pattern in observed rates. Gaps show that the
# model does not reproduce every group perfectly. Since the same data fit and assess
# the model, this plot is not out-of-sample validation.

# %% [markdown]
# ## 5. Interpretation and Discussion
#
# Descriptive evidence, Welch's t-test, and both logistic models tell a consistent
# story: bookings made further in advance have higher cancellation risk. The adjusted
# model shows that this association remains after accounting for observed hotel,
# seasonal, price, stay, party-size, and customer-history differences. The City Hotel
# has a higher unadjusted cancellation rate, and booking horizons vary by month.
# Previous cancellation signals higher risk, while repeat and previously successful
# guests tend to cancel less often.
#
# The data contain only two hotels and are observational, so causal conclusions are not
# possible. Important explanations such as customer purpose and competitor prices are
# unavailable. Independence cannot be verified because there is no booking or customer
# identifier, and identical observations cannot reliably be labeled erroneous. Some
# fields may have been updated after reservation. The simple logistic specification may
# also miss nonlinear or dependent relationships.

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
# Course materials: Unit 5; Final Project Guidelines; Sample Final Project; Proposal
# for Final Project.
