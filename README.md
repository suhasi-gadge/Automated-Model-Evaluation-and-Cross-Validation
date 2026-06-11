# Automated Model Evaluation and Cross-Validation

## Project Overview

This project automates model evaluation for a tabular classification problem. It demonstrates a repeatable workflow for loading a dataset, splitting data into training and testing sets, training multiple scikit-learn models, running k-fold cross-validation, and reporting evaluation metrics.

## Dataset

The project uses the **Breast Cancer Wisconsin Diagnostic Dataset**, a public tabular dataset available through `sklearn.datasets.load_breast_cancer`.

- Task type: Binary classification
- Rows: 569
- Features: 30 numeric features
- Target classes: Malignant and benign

## Models Used

The script evaluates two scikit-learn models:

1. `LogisticRegression`
2. `RandomForestClassifier`

## Evaluation Metrics

Because this is a classification task, the script reports:

- Accuracy
- Precision
- Recall
- F1-score

Metrics are calculated for:

- Holdout test set
- 5-fold stratified cross-validation on training data

## Files

```text
automated-model-evaluation/
├── evaluate_model.py
├── model_evaluation_demo.ipynb
├── requirements.txt
└── README.md
```

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the script directly

```bash
python evaluate_model.py
```

### 3. Run the notebook

Open Jupyter Notebook or JupyterLab:

```bash
jupyter notebook model_evaluation_demo.ipynb
```

Then run all notebook cells.

## Script Design

`evaluate_model.py` is designed to be reusable. It includes separate functions for:

- Loading the dataset
- Defining models
- Evaluating test-set performance
- Running cross-validation
- Returning a summary DataFrame

The main function is:

```python
from evaluate_model import run_evaluation

results_df = run_evaluation()
```

## Expected Output

The output includes a printed report for each model and a summary table with columns such as:

- `test_accuracy`
- `test_precision`
- `test_recall`
- `test_f1`
- `cv_accuracy_mean`
- `cv_accuracy_std`
- `cv_precision_mean`
- `cv_precision_std`
- `cv_recall_mean`
- `cv_recall_std`
- `cv_f1_mean`
- `cv_f1_std`

## GitHub Submission Instructions

1. Create a new GitHub repository, for example: `automated-model-evaluation`.
2. Upload all files from this project folder.
3. Confirm that `evaluate_model.py` and `model_evaluation_demo.ipynb` are visible in the repository.
4. Copy the repository URL.
5. Submit the URL in the task comment.
