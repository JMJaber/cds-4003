# ✈️ Flight Delay Prediction

CDS-4003 Data Science for Business Applications · CRISP-DM project · deployed with Streamlit

**Live app:** https://jmjaber-flight-delay.streamlit.app  
**Code:** https://github.com/JMJaber/cds-4003  
**Slides:** `Flight_Delay_Prediction.pptx`

## The project in one minute

About 1 in 5 US flights arrives late, and every late flight costs the airline money: missed connections, rebooking, crew overtime. We built a model that uses **only the flight schedule** (airline, airports, month, day, departure hour, distance) to predict whether a flight will **arrive 15+ minutes late**. The operations team can use it the day before to prepare for the riskiest flights.

| Item | Value |
|---|---|
| Raw data | 306,000 rows × 32 columns (made by `make_dataset.py`) |
| After cleaning | 256,401 flights |
| Task | Binary classification (delayed ≥ 15 min: yes / no) |
| Models | Logistic Regression, Decision Tree, Random Forest |
| Final model | Random Forest (tuned), decision threshold 0.46 |
| Recall (delays caught) | **76.3%** |
| ROC AUC | **0.662** |
| Business result | AED 1.47M cheaper than the best simple strategy on 51,281 test flights |

## Files

| File | What it is |
|---|---|
| `make_dataset.py` | Builds the dirty dataset `flights_raw.csv.gz` from the Kaggle file and checks the project rules |
| `flights_raw.csv.gz` | The dirty dataset (306,000 × 32, compressed) that the notebook starts from |
| `flight_delay_project.ipynb` | The main notebook: every CRISP-DM step, with outputs |
| `app.py` | The Streamlit website |
| `flight_delay_model.joblib` | Saved pipeline (one-hot encoding → scaling → Random Forest) |
| `model_metrics.json` | Scores, threshold, costs and chart data shown in the app |
| `app_sample.csv` | 30,000 cleaned flights for the app charts |
| `routes.csv` | Typical distance and flight time per route (used by the app) |
| `requirements.txt` | Packages for Streamlit Cloud |
| `Flight_Delay_Prediction.pptx` | Presentation slides (14 slides, with speaker notes) |

The original Kaggle file (`flights.csv`, 592 MB) is not uploaded. You only need it to rebuild the dataset: download it from
[Kaggle: usdot/flight-delays](https://www.kaggle.com/datasets/usdot/flight-delays) and run `python make_dataset.py flights.csv` (same seed, same result).

## 1. Business Understanding
- **Question:** using only schedule information, can we predict which flights will arrive at least 15 minutes late?
- **Costs:** a missed delay (false negative) costs **AED 1,000**; a false alarm (false positive) costs **AED 200**.
- **Success criteria:** recall ≥ 60%, ROC AUC ≥ 0.65, and a lower total cost than "do nothing" and "prepare for every flight".

## 2. Data Understanding
The generator samples **300,000 real flights** from the 2015 US DOT dataset (5.8M flights) and adds extra problems on purpose.
What we found:
- **Missing values:** AIRLINE 3%, DISTANCE 5%, SCHEDULED_TIME 4%, DAY_OF_WEEK 2%, SCHEDULED_DEPARTURE 2%, delay causes 82%, cancellation reason 98.5%
- **Inconsistent labels:** the same airline written as `AA`, `aa`, ` AA ` and `American Airlines`
- **Wrong type:** some distances stored as text (`"1448 miles"`)
- **Impossible values:** negative distances, negative or 9,999-minute flight times
- **Mixed date formats:** `2015-07-24` and `24/07/2015`
- **Duplicates:** 6,000 repeated rows
- **Source issue:** every October flight uses numeric airport IDs instead of codes
- **Leakage risk:** `DEPARTURE_DELAY` correlates 0.95 with `ARRIVAL_DELAY`, but it is only known after take-off, so it is not used

## 3. Data Preparation
1. Removed duplicates, cancelled/diverted flights (they have no arrival delay) and October rows with numeric airport IDs
2. Cleaned airline labels, converted distance to a number, parsed both date formats
3. Turned impossible values into missing values
4. Filled missing values: day of week from the date; distance and flight time from the route median. Dropped rows with no airline or departure time
5. Created `DEP_HOUR` and the target `DELAYED`
6. Kept 8 features known before the flight
7. **One-hot encoded the categories first, then scaled everything** with `StandardScaler`, both inside one Pipeline (fitted on training data only)

Rows: 306,000 → 300,000 → 294,678 → 269,770 → **256,401**. Split 80/20 (stratified): 205,120 train / 51,281 test.

## 4. Modeling
All models use `class_weight="balanced"` because only 19% of flights are delayed.

| Model | Train AUC | Test AUC | Test Recall | Test F1 |
|---|---|---|---|---|
| Logistic Regression | 0.633 | 0.634 | 0.603 | 0.365 |
| Decision Tree | 0.656 | 0.642 | 0.641 | 0.371 |
| Random Forest | 0.663 | 0.653 | 0.648 | 0.377 |
| **Random Forest (tuned)** | 0.687 | **0.662** | **0.658** | **0.383** |

(threshold 0.5) 5-fold cross-validation AUC: 0.650 ± 0.004 (stable). GridSearchCV picked `max_depth=16, min_samples_leaf=20`.

## 5. Evaluation
The decision threshold (**0.46**) was chosen to give the lowest total cost, using cross-validated predictions on the training data.

| On the test set | Value |
|---|---|
| Recall | 76.3% (7,522 of 9,853 delays caught) |
| Precision | 25.1% |
| ROC AUC | 0.662 |
| Accuracy | 51.7% |

| Strategy | Total cost (AED) |
|---|---|
| Do nothing | 9,853,000 |
| Prepare for every flight | 8,285,600 |
| **Our model** | **6,818,800** |

The riskiest 10% of flights are delayed 37.8% of the time, about **2×** the average (19.2%).
The most important feature is the **departure hour**: delays build up during the day.
All three success criteria are met. **Limitation:** without weather and air-traffic data the model ranks risk but can't predict exact outcomes, so it should be used for low-cost preparation only.

## 6. Deployment
The pipeline is saved with `joblib` and served by a Streamlit app with four tabs: **Predict a flight**, **Delay insights**, **Model results** and **About**.
**Monitoring:** compare predictions with actual arrivals every week, and retrain if recall drops below 60%.

## Run it yourself
```bash
git clone https://github.com/JMJaber/cds-4003.git
cd cds-4003
pip install -r requirements.txt matplotlib seaborn jupyter
jupyter notebook flight_delay_project.ipynb  # re-run the analysis (data is included)
streamlit run app.py                         # run the website locally
```
