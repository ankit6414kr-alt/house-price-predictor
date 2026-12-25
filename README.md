# House Price Predictor

A beginner-friendly machine-learning project that predicts California median house
values from census data.

## What it does

- Downloads the California housing dataset through scikit-learn.
- Splits the data into training and test sets.
- Trains and compares a linear regression model and a random forest model.
- Saves the better model to `models/house_price_model.joblib`.
- Provides a command-line interface for predicting a house value.

## Setup

From the project directory:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Train

```powershell
py -m src.train
```

The first run requires internet access because scikit-learn downloads the dataset.
The download is cached locally for later runs.

## Test

```powershell
py -m pytest
```

## Predict

After training:

```powershell
py -m src.predict `
  --med-inc 5.5 `
  --house-age 30 `
  --ave-rooms 6 `
  --ave-bedrms 1 `
  --population 1500 `
  --ave-occupancy 3 `
  --latitude 34 `
  --longitude -118
```

The input fields are:

- `med-inc`: median income in tens of thousands of dollars
- `house-age`: median house age in years
- `ave-rooms`: average rooms per household
- `ave-bedrms`: average bedrooms per household
- `population`: block population
- `ave-occupancy`: average household size
- `latitude`: geographic latitude
- `longitude`: geographic longitude

The prediction is shown in U.S. dollars.

## Project files

- `src/data.py`: loads and splits the dataset.
- `src/train.py`: trains, evaluates, compares, and saves models.
- `src/predict.py`: loads the saved model and predicts one house value.
- `tests/test_pipeline.py`: checks the model-building and evaluation functions.

