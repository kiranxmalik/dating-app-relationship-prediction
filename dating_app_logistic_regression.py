"""Reproduce the original eight-feature balanced Logistic Regression results.

Usage:
  python dating_app_logistic_regression.py --data dating_app_behavior_dataset_extended1.csv
  python dating_app_logistic_regression.py --data dating_app_behavior_dataset.xlsx

Dependencies: pandas, numpy, scikit-learn, openpyxl (for Excel).
This reproduces the model in the summative report, not the later expanded-feature experiment.
"""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ['location_type', 'app_usage_time_min', 'swipe_right_ratio',
            'profile_pics_count', 'bio_length', 'InterestCount',
            'last_active_hour', 'swipe_time_of_day']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, help='Original .xlsx or extended .csv source')
    args = parser.parse_args()
    path = Path(args.data)
    if path.suffix.lower() == '.csv':
        df = pd.read_csv(path)
    elif path.suffix.lower() == '.xlsx':
        df = pd.read_excel(path, engine='openpyxl')
    else:
        parser.error('Use a .csv or .xlsx dataset')
    needed = (set(FEATURES) - {'InterestCount'}) | {'interest_tags', 'match_outcome'}
    missing = sorted(needed - set(df.columns))
    if missing:
        raise ValueError(f'Missing required fields: {missing}')

    df['InterestCount'] = df['interest_tags'].fillna('').map(
        lambda value: sum(bool(tag.strip()) for tag in str(value).split(',')))
    X = df[FEATURES]
    y = df['match_outcome'].eq('Relationship Formed').astype(int)
    numeric = X.select_dtypes(include='number').columns.tolist()
    categorical = X.select_dtypes(exclude='number').columns.tolist()
    preprocess = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
                              ('scale', StandardScaler())]), numeric),
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                                  ('encode', OneHotEncoder(handle_unknown='ignore'))]), categorical),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model = Pipeline([
        ('preprocess', preprocess),
        ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000,
                                          random_state=42)),
    ])
    model.fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]
    predicted = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    print(f'Dataset: {len(df):,} records; positive outcomes: {y.sum():,}')
    print(f'Test: {len(y_test):,} records; positive outcomes: {y_test.sum():,}')
    print(f'Precision: {precision_score(y_test, predicted):.6f}')
    print(f'Recall: {recall_score(y_test, predicted):.6f}')
    print(f'F1-score: {f1_score(y_test, predicted):.6f}')
    print(f'ROC-AUC: {roc_auc_score(y_test, probability):.6f}')
    print(f'PR-AUC: {average_precision_score(y_test, probability):.6f}')
    print(f'Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}')


if __name__ == '__main__':
    main()

