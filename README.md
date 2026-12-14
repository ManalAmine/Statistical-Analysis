# The Early Booking Paradox

A statistical investigation of hotel booking cancellations, focused on whether longer booking lead time is associated with a higher cancellation risk after accounting for hotel, arrival month, price, stay length, party size, and customer history.

## Project structure

```text
.
|-- data/                    # Hotel booking dataset
|-- notebooks/               # Final Jupyter notebook
|-- src/                     # Python export of the analysis
|-- outputs/figures/         # Generated analysis figures
|-- docs/                    # Planning and evaluation notes
|-- references/              # Notes about locally held course references
`-- archive/                 # Earlier analysis versions
```

## Setup

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the analysis

Open the final notebook:

```bash
jupyter notebook notebooks/hotel_cancellation_analysis.ipynb
```

The notebook locates the dataset whether Jupyter starts from the repository root or from the `notebooks` folder.

You can also run the matching Python export from the repository root:

```bash
python src/hotel_cancellation_analysis.py
```

## Data

The included `data/data.csv` file contains 119,390 hotel-booking records and 24 variables. The analysis uses `is_canceled` as the outcome and `lead_time` as its main explanatory variable.

## Main finding

Longer lead time is consistently associated with a higher observed likelihood of cancellation. The relationship remains statistically significant after adjustment for the other modeled booking characteristics. Because the dataset is observational and covers only two hotels, the result should not be interpreted as causal.

## References

- Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41-49. https://doi.org/10.1016/j.dib.2018.11.126
- Antonio, N., de Almeida, A., & Nunes, L. (2017). *Predicting hotel booking cancellations to decrease uncertainty and increase revenue*. Tourism & Management Studies, 13(2), 25-39. https://doi.org/10.18089/tms.2017.13203
