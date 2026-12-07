# Telecom Customer Churn Prediction

Predicting which telecom customers are likely to leave, using a Random Forest classifier.

## About the project
Keeping a customer costs a lot less than finding a new one, so it helps to know who is about to leave. This project uses usage, billing and account details of 3150 customers to predict `Churn`.

Everything is in one notebook, [`customer_churn_random_forest.ipynb`](customer_churn_random_forest.ipynb):

1. Data loading, cleaning and quality checks
2. Exploratory data analysis (distributions, churn by group, correlation, outliers)
3. Feature preparation and a stratified 80/20 train-test split
4. Baseline Random Forest
5. Random oversampling for the imbalanced target (only 15.7% churn)
6. Hyperparameter tuning with `RandomizedSearchCV` and 5-fold cross validation
7. Evaluation, feature importance, saving the model and predicting for a new customer

## Dataset
- File : [`data/Customer_Churn.csv`](data/Customer_Churn.csv)
- 3150 customers, 13 features and the target `Churn`
- Source : Iranian telecom churn data from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)

| Column | Description |
|---|---|
| Call Failure | Number of failed calls |
| Complains | Complaint made (0 = no, 1 = yes) |
| Subscription Length | Months subscribed |
| Charge Amount | Billing level (0 = lowest, 10 = highest) |
| Seconds of Use | Total seconds of calls |
| Frequency of use | Total number of calls |
| Frequency of SMS | Total number of SMS |
| Distinct Called Numbers | Number of different numbers called |
| Age Group | Age bracket (1 to 5) |
| Tariff Plan | 1 = pay as you go, 2 = contractual |
| Status | 1 = active, 2 = non-active (not used as a feature, see the notebook) |
| Age | Age in years |
| Customer Value | Calculated customer value |
| Churn | Target (1 = churned, 0 = stayed) |

## What the data shows
- 83% of the customers who complained churned, against 10% of those who did not.
- Churners use the service far less (about 29 calls and 16 SMS on average, against 77 and 84 for customers who stay).
- Pay as you go customers churn at 16.8%, contract customers at 2.4%.

![Correlation heatmap](images/correlation_heatmap.png)

## Results
Test set of 630 customers:

| Model | Accuracy | Macro F1 | Churn Precision | Churn Recall |
|---|---|---|---|---|
| Baseline Random Forest | 95.24% | 0.9054 | 0.90 | 0.79 |
| + Random Oversampling | 95.40% | 0.9128 | 0.86 | 0.85 |
| Tuned Random Forest | 96.03% | 0.9254 | 0.87 | 0.88 |

Tuned model : ROC-AUC 0.985, PR-AUC 0.902, cross validation macro F1 0.904.

| Confusion matrix | ROC curves |
|---|---|
| ![Confusion matrix](images/confusion_matrix_tuned.png) | ![ROC curves](images/roc_curve_comparison.png) |

![Feature importance](images/feature_importance.png)

## Project structure
```
Customer-Churn-Prediction/
├── customer_churn_random_forest.ipynb
├── data/
│   └── Customer_Churn.csv
├── images/
├── requirements.txt
└── README.md
```
Running the notebook creates a `models/` folder with the saved model.

## How to run
```bash
git clone https://github.com/<your-username>/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
pip install -r requirements.txt
jupyter notebook customer_churn_random_forest.ipynb
```
Run the cells from top to bottom. The tuning step takes a few minutes.

## Limitations
- The 300 duplicate rows were not removed before the split, so the scores may be a little high.
- The same test set was used to compare the three models.

## Tools used
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, joblib
