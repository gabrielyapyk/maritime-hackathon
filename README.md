# Maritime PSC Deficiency Severity Predictor

A machine learning model that predicts the severity of Port State Control (PSC) inspection deficiencies from vessel and deficiency data.

## Overview

This model takes PSC inspection records — including deficiency text descriptions, vessel attributes, and port/authority metadata — and predicts a severity label: **Low**, **Medium**, or **High**.

Internally it predicts a continuous `average_severity` score and maps it to a label:
- `<= 1.49` → Low
- `1.50 – 2.49` → Medium
- `>= 2.50` → High

## How It Works

1. **Input data** — loads `Integrated_Dataset_with_Average_Severity_New.csv`
2. **Preprocessing** — three parallel pipelines via `ColumnTransformer`:
   - `def_text` (deficiency description) → TF-IDF (top 5,000 features)
   - Numerical columns → `StandardScaler`
   - Categorical columns → `OneHotEncoder`
3. **Model** — `RandomForestRegressor` (100 trees)
4. **Evaluation** — reports MSE and a classification report (Low / Medium / High)
5. **Saved model** — exported to `psc_severity_model.pkl` via `joblib`

## Requirements

```
pandas
scikit-learn
joblib
```

Install with:

```bash
pip install pandas scikit-learn joblib
```

## Usage

### Train and evaluate

```bash
python Maritime.py
```

This trains the model, prints evaluation metrics, and saves `psc_severity_model.pkl`.

### Predict on new records

Use the `predict_severity` function with a dictionary of field values:

```python
from Maritime import predict_severity

result = predict_severity({
    'def_text': "Description of the deficiency...",
    'age': 15.0,
    'VesselGroup': "Tanker",
    'PortId': 1234,
    'PscAuthorityId': 3,
    'deficiency_code': 7111,
    'username': "unknown"
})
print(result)  # "Low", "Medium", or "High"
```

Missing columns are automatically filled with `"unknown"` (categorical) or `0` (numerical).

### Batch prediction (commented out in script)

Uncomment Steps 14–18 in `Maritime.py` to run batch predictions on a `psc_severity_test.csv` file. Predictions are saved to `psc_severity_test_with_predictions.csv`.

## Key Features

| Feature | Description |
|---|---|
| `def_text` | Full deficiency/finding text from PSC inspection |
| `age` | Vessel age in years |
| `VesselGroup` | Vessel type (e.g. Offshore, Tanker) |
| `PortId` | Port where the inspection occurred |
| `PscAuthorityId` | Authority that conducted the inspection |
| `deficiency_code` | Numeric deficiency classification code |

## Output Files

| File | Description |
|---|---|
| `psc_severity_model.pkl` | Trained model pipeline (load with `joblib.load`) |
| `psc_severity_test_with_predictions.csv` | Batch prediction output (when enabled) |
