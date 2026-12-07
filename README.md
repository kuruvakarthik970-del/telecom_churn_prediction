# Customer Churn Prediction | Random Forest

> An end-to-end machine learning project that identifies telecom customers who may discontinue a service. The workflow covers exploratory data analysis, feature preparation, class-imbalance handling, Random Forest training, hyperparameter optimization, evaluation, feature importance, and prediction for a new customer.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Model-Random%20Forest-success" alt="Random Forest">
  <img src="https://img.shields.io/badge/Status-Completed-brightgreen" alt="Project status">
</p>

---

## 1. Project Overview

Customer churn occurs when a customer stops using a company's product or service. For telecom businesses, identifying customers who may leave is valuable because retention teams can investigate dissatisfaction and offer suitable support before the customer leaves.

This project builds a binary classification model using customer usage, subscription, complaint, and account-related attributes. Three Random Forest approaches are evaluated:

1. Baseline Random Forest
2. Random Forest with Random Oversampling
3. Tuned Random Forest with Random Oversampling

The final model is selected using a combination of evaluation metrics, with particular attention to **macro F1-score and recall for the churn class** because the dataset is imbalanced.

### Project goals

- Understand customer characteristics and churn patterns through EDA.
- Identify data-quality issues and informative features.
- Build a repeatable preprocessing and modelling pipeline.
- Address class imbalance without resampling the test set.
- Compare baseline, oversampled, and tuned models.
- Interpret model feature importance and translate findings into retention ideas.
- Save the fitted model and use it to predict a new customer's churn status.

---

## 2. Dataset Description

The project uses `Customer Churn.csv`.

| Dataset property | Value |
|---|---:|
| Customers / rows | 3,150 |
| Columns | 14 |
| Input features | 13 |
| Target | `Churn` |
| Missing values | 0 |
| Duplicate rows | 300 |
| Churn = 0 (stayed) | 2,655 (84.3%) |
| Churn = 1 (churned) | 495 (15.7%) |

**Target variable**

- `0` — Customer stayed.
- `1` — Customer churned.

The target distribution is approximately **84:16**, or around **5:1**. Therefore, accuracy alone is not sufficient to judge model quality.

### Feature dictionary

| Feature | Description |
|---|---|
| `Call Failure` | Number of failed calls |
| `Complains` | Whether the customer made a complaint |
| `Subscription Length` | Length of the subscription |
| `Charge Amount` | Customer charge level |
| `Seconds of Use` | Total usage time in seconds |
| `Frequency of use` | Frequency of service usage |
| `Frequency of SMS` | SMS usage frequency |
| `Distinct Called Numbers` | Number of distinct numbers called |
| `Age Group` | Encoded age category |
| `Tariff Plan` | Customer tariff-plan category |
| `Status` | Customer status code |
| `Age` | Encoded age value |
| `Customer Value` | Customer value measure |
| `Churn` | Target label |

> **Data note:** The notebook normalizes column names by stripping leading/trailing spaces and replacing repeated spaces with a single space. It keeps the 300 duplicate rows in the current experiment. `Age` and `Age Group` encode overlapping information.

---

## 3. System Architecture

The architecture below describes the workflow implemented in the notebook. It is a machine-learning experimentation and batch-prediction workflow; it is **not** a deployed live telecom application.

### 3.1 High-Level Architecture (HLA)

The high-level view shows the major components and how data moves through the project.

```mermaid
flowchart TD
    A["Customer Churn CSV"] --> B["Data Loading"]
    B --> C["Data Understanding & Quality Checks"]
    C --> D["Exploratory Data Analysis"]
    D --> E["Feature Preparation"]
    E --> F["Stratified Train-Test Split"]
    F --> G["Preprocessing Pipeline"]
    G --> H["Random Forest Experiments"]
    H --> I["Model Evaluation & Comparison"]
    I --> J["Select Tuned Model"]
    J --> K["Save Model (.pkl)"]
    K --> L["Load Model"]
    L --> M["New Customer Data"]
    M --> N["Churn Prediction"]
    N --> O["Likely to Churn / Likely to Stay"]
```

**HLA component responsibilities**

| Component | Responsibility |
|---|---|
| Data source | Supplies historical customer records |
| Data understanding | Checks shape, types, nulls, duplicates and value ranges |
| EDA | Studies distributions, churn patterns, correlations and outliers |
| Feature preparation | Separates target and predictors; removes `Status` |
| Preprocessing | One-hot encodes categorical predictors and passes numerical predictors through |
| Model training | Trains baseline, oversampled and tuned Random Forest models |
| Evaluation | Compares classification and ranking metrics |
| Model persistence | Saves the selected fitted pipeline with Joblib |
| Prediction | Loads the saved pipeline and predicts a new customer's class |

### 3.2 Low-Level Architecture (LLA)

The low-level view describes the internal training and prediction steps, including the specific transformations and model configuration.

```mermaid
flowchart TD
    A["Raw customer dataframe"] --> B["Normalize column names"]
    B --> C["Inspect data quality"]
    C --> D["EDA and churn analysis"]
    D --> E["Separate X and y"]
    E --> F["Drop Status from X"]
    F --> G["Stratified split: 80% train / 20% test"]

    G --> H["Training data"]
    G --> I["Untouched test data"]

    H --> J["ColumnTransformer"]
    J --> K["OneHotEncoder: Complains, Charge Amount, Age Group, Tariff Plan"]
    J --> L["Passthrough: 8 numerical features"]
    K --> M["Transformed training features"]
    L --> M

    M --> N["Baseline Random Forest"]
    M --> O["Random Oversampling"]
    O --> P["Random Forest with oversampling"]
    O --> Q["5-fold Stratified CV + RandomizedSearchCV"]
    Q --> R["Best tuned Random Forest"]

    N --> S["Evaluate on the same test set"]
    P --> S
    R --> S
    I --> S
    S --> T["Compare metrics and select tuned model"]
    T --> U["Save fitted preprocessing + model pipeline"]
```

**Important implementation details**

- The train-test split uses `test_size=0.20`, `random_state=42`, and `stratify=y`.
- The resulting training set contains 2,520 rows and the test set contains 630 rows.
- `Status` is removed because it is closely associated with the churn outcome and may reveal that a customer is already inactive.
- Categorical features are one-hot encoded with `handle_unknown="ignore"`.
- Numerical features are passed through without scaling.
- Random oversampling is applied to training data only; the test set is not oversampled.
- Hyperparameter tuning uses an imbalanced-learn pipeline so oversampling occurs within each cross-validation training fold.

---

## 4. Exploratory Data Analysis (EDA)

The notebook performs data understanding and visual analysis before model training.

### Data quality and preparation checks

- Dataset shape, column names and data types.
- Descriptive statistics.
- Missing-value count and percentage.
- Duplicate-row detection.
- Unique-value counts and feature summaries.
- Numerical and categorical feature separation.
- Negative-value checks for numerical features.

### Visual analysis

- Histograms and KDE plots for numerical distributions.
- Boxplots for outlier inspection.
- Countplots for categorical distributions.
- Boxplots and violin plots comparing features against churn.
- Churn-rate analysis by customer group.
- Correlation heatmap.
- Feature correlation with the target.

### Key EDA findings

| Observation | Finding |
|---|---|
| Class imbalance | 15.7% of customers churned |
| Complaints | 83% churn among customers who complained |
| Customer status | Non-active group had a 47.3% churn rate |
| Tariff plan | Pay-as-you-go group had 16.8% churn; contract group had 2.4% |
| Usage behaviour | Churners showed substantially lower usage |
| Zero usage | 52.6% of customers with zero calls churned |
| Correlation | `Complains` and `Status` had the strongest positive correlations with churn |

### Usage differences

| Feature | Stayed: mean | Churned: mean |
|---|---:|---:|
| Seconds of Use | 5,014 | 1,567 |
| Frequency of use | 77.0 | 29.1 |
| Frequency of SMS | 83.9 | 15.8 |
| Distinct Called Numbers | 25.6 | 12.4 |
| Customer Value | 535.5 | 124.8 |

**Outlier decision:** The IQR method is used to inspect outliers. The identified high usage values are retained because they may represent genuine heavy users rather than data-entry errors. The IQR rule is not treated as meaningful for coded categorical features.

---

## 5. Feature Preparation

### Target and predictor separation

- Target (`y`): `Churn`
- Predictors (`X`): all columns except `Churn`
- `Status` is then removed from `X`.

### Features used by the model

**Categorical features — one-hot encoded**

- `Complains`
- `Charge Amount`
- `Age Group`
- `Tariff Plan`

**Numerical features — passed through**

- `Call Failure`
- `Subscription Length`
- `Seconds of Use`
- `Frequency of use`
- `Frequency of SMS`
- `Distinct Called Numbers`
- `Age`
- `Customer Value`

The preprocessing is wrapped with the classifier in a scikit-learn `Pipeline`, ensuring that training and prediction use the same transformations.

---

## 6. Model Development

### Experiment 1 — Baseline Random Forest

The first model establishes a baseline using a Random Forest classifier.

Main configuration:

- `n_estimators=200`
- `criterion="gini"`
- `max_depth=None`
- `min_samples_split=2`
- `min_samples_leaf=1`
- `random_state=42`
- `n_jobs=-1`

### Experiment 2 — Random Forest with Random Oversampling

The target is imbalanced, so `RandomOverSampler` is used to increase representation of the minority churn class in the training data.

- `sampling_strategy=0.8182`
- `random_state=42`
- Resampling is performed on the training data only.
- The original test distribution remains unchanged.

This experiment improves the model's ability to identify churners, although churn precision decreases slightly.

### Experiment 3 — Hyperparameter-tuned Random Forest

`RandomizedSearchCV` searches for a stronger Random Forest configuration.

| Search setting | Value |
|---|---|
| Search iterations | 25 |
| Cross-validation | 5-fold StratifiedKFold |
| Scoring metric | Macro F1 |
| Random state | 42 |
| Parallel jobs | -1 |

**Best parameters found**

| Parameter | Best value |
|---|---|
| `n_estimators` | 200 |
| `max_depth` | 30 |
| `min_samples_split` | 2 |
| `min_samples_leaf` | 2 |
| `max_features` | `sqrt` |

Best cross-validation macro F1: **0.9045 (90.45%)**.

The oversampler is included inside the imbalanced-learn pipeline during cross-validation. This prevents validation-fold records from being oversampled.

---

## 7. Model Evaluation and Results

All three experiments are evaluated on the same 630-row test set. The test set retains its original class distribution.

### Model comparison

| Model | Accuracy | Macro F1 | Churn Precision | Churn Recall | Churn F1 |
|---|---:|---:|---:|---:|---:|
| Baseline Random Forest | 95.24% | 0.9054 | 0.90 | 0.79 | 0.84 |
| Random Forest + Random Oversampling | 95.40% | 0.9128 | 0.86 | 0.85 | 0.85 |
| **Tuned Random Forest + Oversampling** | **96.03%** | **0.9254** | **0.87** | **0.88** | **0.87** |

### Final model metrics

| Metric | Test result |
|---|---:|
| Accuracy | 96.03% |
| Macro precision | 0.9237 |
| Macro recall | 0.9272 |
| Macro F1-score | 0.9254 |
| Churn precision | 0.87 |
| Churn recall | 0.88 |
| Churn F1-score | 0.87 |
| ROC-AUC | 0.985 |
| Average precision / PR-AUC | 0.902 |
| Best cross-validation macro F1 | 0.9045 |

### Final classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Not Churn (0) | 0.98 | 0.98 | 0.98 | 531 |
| Churn (1) | 0.87 | 0.88 | 0.87 | 99 |
| Macro average | 0.92 | 0.93 | 0.93 | 630 |
| Weighted average | 0.96 | 0.96 | 0.96 | 630 |

### What the results mean

- The tuned model correctly classified 96.03% of the test records.
- It identified 87 of the 99 churners, giving churn recall of approximately 88%.
- It missed 12 churners and incorrectly flagged 13 customers who stayed.
- Oversampling increased churn recall from 0.79 to 0.85.
- Tuning increased churn recall further to 0.88 and macro F1 to 0.9254.

**Metric interpretation matters:** The baseline model had slightly higher ROC-AUC (0.987) and average precision (0.912) than the tuned model (0.985 and 0.902). The tuned model's improvement is primarily in its classification results at the default decision threshold, not in ranking customers by churn probability.

---

## 8. Feature Importance

The tuned Random Forest's impurity-based feature importance indicates which transformed features contributed most to its splits.

| Feature | Importance |
|---|---:|
| Frequency of use | 0.1539 |
| Seconds of Use | 0.1307 |
| Customer Value | 0.1176 |
| Complains = 0 | 0.1072 |
| Complains = 1 | 0.0993 |
| Distinct Called Numbers | 0.0805 |
| Subscription Length | 0.0768 |
| Frequency of SMS | 0.0735 |
| Call Failure | 0.0560 |
| Charge Amount = 0 | 0.0241 |
| Age | 0.0230 |

The two one-hot complaint features together account for approximately **0.2065** importance. Customer usage and complaint-related information are prominent in the fitted model.

> Feature importance is model-specific and does not establish causation. Impurity-based importance can favour some feature types and should be interpreted as an indication, not proof, of business impact.

---

## 9. Business Insights and Retention Ideas

The EDA and model results suggest several actions a telecom retention team could investigate:

1. **Respond quickly to complaints:** Customers who complained had a much higher churn rate in this dataset.
2. **Monitor falling usage:** Lower call, SMS and overall usage are useful warning signals.
3. **Review zero-usage accounts:** Customers with no calls may need a proactive check-in.
4. **Understand plan differences:** The observed churn rate was lower among contract customers than pay-as-you-go customers.
5. **Prioritize customers using model scores:** A retention team could review customers with higher predicted churn risk first.

These are observations and possible interventions based on this dataset. They should be tested with business experiments before being treated as guaranteed ways to reduce churn.

---

## 10. Saving and Using the Model

The notebook saves the complete fitted pipeline, including preprocessing and the tuned classifier, using Joblib:

```python
import joblib

joblib.dump(
    best_model,
    "models/customer_churn_random_forest.pkl"
)
```

Load the saved model:

```python
import joblib

loaded_model = joblib.load(
    "models/customer_churn_random_forest.pkl"
)
```

### Predict for a new customer

The input must contain the same predictor columns used during training. Do not include the target `Churn` or the excluded `Status` column.

```python
import pandas as pd

new_customer = pd.DataFrame([{
    "Call Failure": 8,
    "Complains": 0,
    "Subscription Length": 30,
    "Charge Amount": 2,
    "Seconds of Use": 2500,
    "Frequency of use": 40,
    "Frequency of SMS": 20,
    "Distinct Called Numbers": 25,
    "Age Group": 3,
    "Tariff Plan": 1,
    "Age": 30,
    "Customer Value": 1500
}])

prediction = loaded_model.predict(new_customer)

if prediction[0] == 1:
    print("Customer is likely to CHURN.")
else:
    print("Customer is likely to STAY.")
```

The notebook also verifies that predictions from the reloaded model match predictions from the fitted model.

---

## 11. Project Structure

A recommended repository layout:

```text
customer-churn-prediction/
│
├── data/
│   └── Customer_Churn.csv
│
├── models/
│   └── customer_churn_random_forest.pkl
│
├── notebooks/
│   └── random_forst_churn.ipynb
│
├── README.md
└── requirements.txt
```

The notebook currently reads `data/Customer_Churn.csv` and saves the model to `models/customer_churn_random_forest.pkl`. Place or rename the CSV to match that path before running the notebook from the repository root.

---

## 12. Installation and Execution

### Prerequisites

- Python 3.x
- Jupyter Notebook or JupyterLab

### Step 1 — Clone the repository

```bash
git clone <your-repository-url>
cd customer-churn-prediction
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3 — Install dependencies

Create a `requirements.txt` file containing:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
imbalanced-learn
joblib
jupyter
```

Then run:

```bash
pip install -r requirements.txt
```

### Step 4 — Add the dataset

Create the `data` directory if it does not exist and place the CSV there with the filename:

```text
data/Customer_Churn.csv
```

### Step 5 — Run the notebook

```bash
jupyter notebook
```

Open `notebooks/random_forst_churn.ipynb` (or the notebook's actual repository location) and run the cells.

The notebook performs EDA, trains and compares the models, evaluates the tuned model, saves the pipeline, and demonstrates a new-customer prediction. Hyperparameter search may take time depending on your hardware.

---

## 13. Limitations

The reported scores should be interpreted with the following limitations in mind:

- **Duplicate records:** 300 duplicate rows were retained before the train-test split. Identical records may therefore occur in both sets and make evaluation scores optimistic.
- **Test-set reuse:** The same test set was used to compare the three approaches and report final performance. A separate validation set or nested evaluation would provide a cleaner final estimate.
- **Single, relatively small dataset:** The dataset contains 3,150 records from one source, so performance may not generalize to other telecom providers or customer populations.
- **Status excluded:** `Status` was removed because it may reveal that a customer is already inactive. Its usefulness depends on when that information becomes available in a real business process.
- **Age and Age Group overlap:** Both are retained even though they encode overlapping information.
- **Feature importance limitations:** Impurity-based importance is not causal and can be biased toward features with more possible split points.

---

## 14. Future Improvements

- Remove duplicate rows and rerun the full experiment.
- Evaluate on a separate untouched hold-out set.
- Compare Random Forest with Logistic Regression, XGBoost and LightGBM.
- Experiment with class weights, SMOTE and other imbalance strategies.
- Tune the decision threshold based on the business cost of missed churners versus unnecessary retention offers.
- Use SHAP to explain individual predictions.
- Validate the model on additional telecom datasets.
- Build a Streamlit interface or API for interactive predictions.
- Monitor model performance and data drift if deployed.

---

## 15. Conclusion

This project demonstrates an end-to-end customer churn classification workflow using Random Forest. Starting from data quality checks and detailed EDA, it builds a preprocessing pipeline, compares different imbalance-handling strategies, tunes model hyperparameters, evaluates classification and ranking performance, and saves a reusable prediction pipeline.

The tuned Random Forest achieved **96.03% test accuracy**, **0.9254 macro F1**, and **0.88 recall for the churn class**. The experiments also show why evaluating an imbalanced classification problem requires more than accuracy alone.

The results are promising for this dataset, while the duplicate records and test-set reuse remain important evaluation limitations to address in the next iteration.

---

## Author

**Your Name**

- GitHub: [Your GitHub Profile](https://github.com/your-username)
- LinkedIn: [Your LinkedIn Profile](https://www.linkedin.com/in/your-profile/)

---

If you find this project useful, please consider giving the repository a ⭐.
