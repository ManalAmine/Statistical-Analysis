# Hotel Cancellation Project Evaluation

## Revision summary

| Decision | What was done |
|---|---|
| Kept | Missing-value analysis, identical-row comparison, feature creation, suspicious-value checks, IQR outliers, log-transformation example, focused EDA, Welch t-test, hotel chi-square test, Welch ANOVA, two logistic models, and one model diagnostic |
| Removed | Mann-Whitney test, effect-size calculations, extra chi-square tests, interaction and separate-hotel models, VIF, Brier score, likelihood-ratio comparisons, extensive sensitivity models, repeated tables, and long tutorial explanations |
| Combined | Related preprocessing checks, lead-time figures, hotel/lead-time results, seasonal results, and customer-history summaries |

## Rubric evaluation

| Criterion | Points | Evaluation |
|---|---:|---|
| Problem formulation and clarity | 9/10 | The main question is clear, useful, and consistently followed. A little more published background could strengthen the introduction in the final written report. |
| Depth and statistical correctness | 18/20 | The analyses are appropriate and correctly interpreted. Welch methods address unequal variances, and causal claims are avoided. Independence cannot be verified because identifiers are unavailable. |
| Data preprocessing and exploration | 14/15 | Missing values, identical rows, suspicious records, IQR outliers, derived variables, and transformation are handled clearly. Identical observations are responsibly retained. |
| Appropriate statistical models | 15/15 | The two required logistic models directly answer the unadjusted and adjusted research questions. ANOVA and hypothesis tests each have a clear purpose. |
| Interpretation and discussion | 14/15 | Important results and limitations are stated accurately. The discussion could be expanded slightly in the final PDF with comparison to one or two relevant studies. |
| Code organization and reproducibility | 10/10 | The notebook executes sequentially with no errors. Code is divided into small logical cells, and `src/hotel_cancellation_analysis.py` matches the notebook code. |
| Visualizations | 9/10 | Eight focused, labeled figures support the research question. The outlier figure is necessarily compressed by the extreme ADR value, but it still demonstrates the issue. |
| Writing quality and structure | 5/5 | The organization follows the required sections and is concise, readable, and much closer to the professor's sample. |
| **Estimated total** | **94/100** | **Strong final-project notebook.** |

## Verified status

- Dataset used: `data/data.csv` with 119,390 original rows.
- Final analysis data: 119,389 rows after removing one negative ADR record.
- Notebook: 39 cells, including 18 code cells and 21 Markdown cells.
- Largest code cell: 31 lines.
- Execution: 0 errors and 0 unexecuted code cells.
- Figures: 8 focused figures, all visually inspected.
- Logistic models: exactly the two specifications requested.

## Main verified findings

- Overall cancellation rate is about 37%.
- Mean lead time is 144.85 days for canceled bookings and 79.98 days for non-canceled bookings; the Welch mean difference is 64.87 days (95% CI 63.58 to 66.15).
- Cancellation is 41.73% at the City Hotel and 27.76% at the Resort Hotel; the hotel chi-square test is significant.
- Welch ANOVA finds that mean lead time differs across arrival months.
- In the adjusted logistic model, 30 additional lead-time days correspond to an odds ratio of 1.177 (95% CI 1.172 to 1.182), holding the included variables constant.
- The adjusted model's McFadden pseudo R-squared is 0.146 and its AIC is 134,503.

## Remaining submission work

The notebook itself is complete. The professor's instructions also request a submitted PDF report, preferably prepared in LaTeX. Before submission, export or adapt the notebook into that final report format and confirm any course-specific cover-page requirements. Adding one or two relevant literature references would strengthen the introduction and discussion without making the analysis more complex.
