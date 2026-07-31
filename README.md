Task-3: Decision Tree Classifier - Bank Marketing Prediction

This project builds a Decision Tree Classifier to predict whether a customer 
will subscribe to a term deposit, based on their demographic and behavioral 
data from a bank marketing campaign.

## Task
Build a decision tree classifier to predict whether a customer will purchase 
a product or service based on their demographic and behavioral data. Use a 
dataset such as the Bank Marketing dataset from the UCI Machine Learning Repository.

## Dataset
Bank Marketing dataset (`bank-full.csv`)

Source: [UCI Machine Learning Repository - Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

The dataset contains 45,211 records with 17 features including:
- **Demographic:** age, job, marital status, education
- **Financial:** balance, housing loan, personal loan, default status
- **Campaign-related:** contact type, month, day, duration, campaign, pdays, 
  previous, poutcome
- **Target (`y`):** whether the customer subscribed to a term deposit (yes/no)

## What this notebook does

### 1. Data Preparation
- Loaded and inspected the dataset (`df.info()`, `df.isnull().sum()`)
- No missing values found
- Encoded all categorical (text) columns into numeric form using `LabelEncoder`

### 2. Model Building
- Split data into features (X) and target (y)
- Split into 80% training and 20% testing sets
- Trained a `DecisionTreeClassifier` using entropy as the split criterion, 
  with `max_depth=5` to prevent overfitting
- Applied `class_weight="balanced"` to handle class imbalance (only ~12% of 
  customers said "Yes" in the original data)

### 3. Model Evaluation
- Accuracy score
- Classification report (precision, recall, F1-score)
- Confusion matrix (as a heatmap)
- Feature importance ranking

### 4. Predictions
- Displayed sample predictions in Yes/No format
- Compared actual vs predicted outcomes
- Verified the model's ability to correctly identify "Yes" cases after balancing

## Key Insights
- **`duration`** (length of the last call) is by far the strongest predictor 
  of whether a customer subscribes, followed by `contact`, `pdays`, and `housing`.
- The dataset is highly imbalanced — only ~12% of customers actually subscribed.
- Without balancing, the model achieved high accuracy but missed most actual 
  "Yes" customers (low recall for the minority class).
- After applying `class_weight="balanced"`, recall for the "Yes" class improved 
  significantly (~82%), meaning the model now catches most real potential 
  subscribers — at the cost of more false positives and slightly lower overall accuracy.

## Tools used
- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn (DecisionTreeClassifier, LabelEncoder, train_test_split, metrics)

## Output
- Trained decision tree model
- Evaluation metrics and confusion matrix heatmap
- Feature importance chart
- Sample predictions comparing actual vs predicted outcomes
