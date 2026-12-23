# CS-402L Lab 12 – Bicycle Rental Demand Predictor

## 1. Project overview

This project builds a Streamlit website for bicycle rental operators. It answers two questions from one set of inputs:

1. **Regression:** How many rentals should be expected in one hour?
2. **Classification:** Is demand likely to reach the capacity threshold of 100 rentals per hour?

The website displays both predictions separately.

## 2. Dataset source

- Dataset: UCI Bike Sharing Dataset – hourly data (`hour.csv`)
- Source: https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset
- Creator: Hadi Fanaee-T (2013)
- DOI: https://doi.org/10.24432/C5W894
- Target: `cnt`, total hourly rentals
- Target units: rentals per hour

The training script downloads the CSV automatically into `data/hour.csv` if it is not already present.

## 3. User need and threshold

**User:** Bicycle rental operator.

**Decision:** Estimate hourly demand and decide whether staff should prepare for demand reaching the available capacity.

**Threshold:** 100 rentals per hour. This is the capacity scenario used in the lab handout. A missed shortage (false negative) is considered more costly than an unnecessary alert (false positive), so recall is the primary classifier-selection metric.

## 4. Features and leakage prevention

Features used:
- `season`, `mnth`, `hr`, `weekday`
- `holiday`, `workingday`, `weathersit`
- `temp`, `atemp`, `hum`, `windspeed`

Target:
- `cnt`

Excluded:
- `instant`: record identifier.
- `dteday`: used to preserve chronological order, not supplied as a model feature.
- `casual` and `registered`: their sum reveals `cnt`, so including them would cause target leakage.
- `yr`: excluded from the visitor inputs.

The original UCI weather variables are normalized. Temperature, feels-like temperature, humidity and wind speed are represented on the dataset's normalized 0–1 scale.

## 5. Pandas investigation and cleaning

The script reports:
- `df.info()`
- `df.isna().sum()`
- `df.duplicated().sum()`
- Rows before and after cleaning
- Class counts for each data partition
- Average rental count grouped by hour

Cleaning decision: exact duplicate rows are removed because they are redundant. Missing numerical/categorical values, if any, are handled by imputers inside the model pipelines. The training script also creates `hourly_rentals.png`.

## 6. Data split and fair comparison

Rows are sorted by date and hour, then divided chronologically:
- 60% training
- 20% validation
- 20% testing

The same partitions are used for all models. Chronological splitting is used because the task concerns future demand. Preprocessing is part of each pipeline and is fitted on training rows only.

## 7. Models

### Regression
- Linear Regression
- Baseline: always predicts the median rental count from the training data.
- Metric: Mean Absolute Error (MAE), measured in rentals per hour.

### Classification
Four models are compared:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)

Recall is the primary selection metric because missing a real capacity alert is considered costly. Precision is used to break ties. Numerical inputs are scaled for Logistic Regression and SVM.

## 8. Actual results

Run `python train_model.py` and copy the actual values from `metrics_report.txt` into this section. Do not invent or estimate scores.

- Rows before cleaning: **[fill from report]**
- Rows after cleaning: **[fill from report]**
- Validation Linear Regression MAE: **[fill from report]**
- Validation median baseline MAE: **[fill from report]**
- Selected classifier: **[fill from report]**
- Test MAE: **[fill from report]**
- Test recall: **[fill from report]**
- Test precision: **[fill from report]**
- Test accuracy: **[fill from report]**
- Confusion matrix: **[fill from report]**

Paste the completed classifier comparison table from `metrics_report.txt` here.

## 9. Run locally

Open PowerShell or the VS Code terminal in this folder.

Install packages:

```powershell
python -m pip install -r requirements.txt
```

Train and evaluate models:

```powershell
python train_model.py
```

Start the website:

```powershell
python -m streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`).

Stop Streamlit with `Ctrl+C`.

## 10. Demonstration tests

Complete these three checks in the browser and record the actual result.

| Test | Input / action | Expected behaviour | Actual result |
|---|---|---|---|
| Below-cutoff scenario | Enter valid inputs for a low-demand scenario, such as hour 3, then click Predict | Website displays both the numerical estimate and classifier decision | [record result] |
| At/above-cutoff scenario | Enter valid inputs for a busy scenario, such as hour 8 on a working day, then click Predict | Website displays both predictions and any capacity alert | [record result] |
| Invalid entry | Try an out-of-range value, such as hour 25, or a value outside 0–1 for normalized weather inputs | Widget constraints prevent invalid input; no new prediction should be shown | [record result] |

The first two rows describe test scenarios, not guaranteed model outcomes. Record what the trained models actually predict.

Also verify one valid input directly in Python using the same saved pipelines and the same feature values. Compare the unrounded results with the website before rounding.

## 11. Model limitation

The dataset represents historical bicycle rentals in Washington, D.C. during 2011–2012. Demand patterns may differ at another location or in the present day. The prediction is a planning aid, not a guarantee. Staff should check live demand, weather and actual fleet availability before acting.

## 12. Screenshots to include

Add three browser screenshots to this README or a `screenshots/` folder:
1. Valid prediction below the cutoff scenario.
2. Valid prediction at/above the cutoff scenario.
3. Invalid-input validation.

## 13. GitHub submission

Required location in the course repository:

`Semester_7/Data_Science_Lab/Lab_12`

Include:
- `train_model.py`
- `app.py`
- `requirements.txt`
- `README.md`
- `data/hour.csv` (public dataset, if permitted by your repository instructions)
- `hourly_rentals.png`
- Three browser screenshots

Do not commit:
- `model/models.joblib` (generated model file)
- Virtual environments
- Private data
- Python cache files

## 14. Dataset citation

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
