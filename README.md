# House Price Predictor

A beginner-friendly machine-learning project that predicts California median house
values from census data.

![App screenshot](screenshot.png)

## Live demo

[Try the live app](https://house-price-predictor-b1v5.onrender.com)

## What it does

- Downloads the California housing dataset through scikit-learn.
- Splits the data into training and test sets.
- Uses 5-fold cross-validation to compare linear regression and random forest.
- Evaluates the selected model on a separate test set.
- Saves the better model to `models/house_price_model.joblib`.
- Includes the trained model so predictions work without downloading the dataset.
- Provides a command-line interface and a Flask web app for predictions.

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

Training is optional for predictions because `models/house_price_model.joblib`
is included in the repository.

## Results

Random forest was selected using cross-validation on the training data.
The test set was not used to choose the model.

| Metric | Value |
| --- | --- |
| Cross-validation RMSE | 0.513 (about $51,300) |
| Test RMSE | 0.506 (about $50,600) |
| Test R² | 0.804 |

The model is trained on 1990 California census data, so its estimates do not
reflect current house prices.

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

## Run the web app

After training:

```powershell
py -m flask --app app run
```

Open `http://127.0.0.1:5000` in a browser. The frontend sends requests to the
Flask `/api/predict` endpoint.

The API accepts a JSON object containing `med_inc`, `house_age`, `ave_rooms`,
`ave_bedrms`, `population`, `ave_occupancy`, `latitude`, and `longitude`.

## Project files

- `src/data.py`: loads and splits the dataset.
- `src/train.py`: trains, evaluates, compares, and saves models.
- `src/predict.py`: loads the saved model and predicts one house value.
- `app.py`: Flask backend and API endpoint.
- `templates/` and `static/`: browser frontend.
- `tests/test_pipeline.py`: checks the model-building and evaluation functions.
- `tests/test_app.py`: checks API validation and frontend page behavior.

