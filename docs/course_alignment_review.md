# Course Alignment Review

The notebook was reviewed against the supplied NumPy, Pandas, Advanced Pandas, and EDA method list. The Netflix-specific instructions in the pasted note do not apply to the hotel dataset, but the programming-level guidance does.

## Simplifications made

| Previous implementation | Simpler replacement | Why it is better here | Course status |
|---|---|---|---|
| `np.log1p(x)` | `np.log(x + 1)` | Produces the same transformation in the current data and uses the NumPy function taught in Chapter 6. | Taught |
| Custom Wilson confidence-interval formula | `proportion_confint(..., method="wilson")` | Removes a long hand-coded formula while retaining a statistically appropriate interval. | Supplementary statistical function |
| scikit-learn AUC and Brier functions | NumPy Brier calculation using `np.mean()` and `np.power()`; AUC removed | Prediction accuracy is not the research objective. This removes an unnecessary library and keeps one simple calibration measure. | NumPy taught; Brier interpretation supplementary |
| Rebuilding all engineered columns for the deduplicated sensitivity sample | Select prepared rows with `df.loc[~raw.duplicated()]` | Avoids repeating preprocessing code and directly uses Pandas methods taught in Chapter 7. | Taught |
| Manual covariance calculation for two hotel-specific interaction confidence intervals | Report the formal interaction coefficient with its model confidence interval, plus simple hotel-specific point estimates and predicted probabilities | Keeps the interaction analysis valid without an unnecessary delta-method calculation. | Regression supplementary; NumPy calculations taught |
| Manual target percentage division | `value_counts(normalize=True)` and `pd.concat()` | Uses direct Pandas functions taught in the course. | Taught |
| Numeric 0/1 labels in plots | `map({0: "Not canceled", 1: "Canceled"})` | Makes figures easier to read and demonstrates a meaningful use of `map()`. | Taught |

## Course methods already used meaningfully

The notebook uses `pd.read_csv()`, `copy()`, `head()`, `info()`, `describe()`, `shape`, `dtypes`, `isna()`, `fillna()`, `dropna()`, `duplicated()`, `loc[]`, Boolean masks, `map()`, `replace()`, `astype()`, `value_counts()`, `groupby()`, `agg()`, `pd.concat()`, `pivot_table()`, `corr()`, `pd.crosstab()`, `pd.cut()`, `pd.qcut()`, `quantile()`, `sort_values()`, `sort_index()`, `to_numpy()`, `np.array()`, `np.arange()`, `np.log()`, `np.sqrt()`, `np.exp()`, `np.mean()`, and `np.power()`.

Functions such as `apply()`, `transform()`, `filter()`, `merge()`, `stack()`, and `explode()` were not forced into the notebook because they do not make this analysis clearer.

## Supplementary methods retained

SciPy hypothesis tests and statsmodels ANOVA, logistic regression, robust standard errors, VIF, and Wilson confidence intervals are retained because the final-project guidelines explicitly require formal statistical inference, diagnostics, and interpretable modeling. These methods go beyond the listed NumPy and Pandas chapters but are necessary for the Statistics for Data Science project.
