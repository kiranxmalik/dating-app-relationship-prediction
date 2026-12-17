"""Reproducible, independently reconstructed dating-app Logistic Regression.

This is a NEW validation model, not the original Copilot-assisted model.
Requires: pandas, numpy, scikit-learn.
Run: python dating_app_logistic_regression.py --data dating_app_behavior_dataset_extended1.csv
"""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = [
    'app_usage_time_min', 'swipe_right_ratio', 'likes_received',
    'mutual_matches', 'profile_pics_count', 'bio_length',
    'message_sent_count', 'emoji_usage_rate', 'last_active_hour',
    'age', 'height_cm', 'weight_kg', 'interest_tags',
    'location_type', 'income_bracket', 'education_level',
    'relationship_intent', 'swipe_time_of_day'
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='dating_app_behavior_dataset_extended1.csv')
    args = parser.parse_args()
    df = pd.read_csv(Path(args.data))
    required = set(FEATURES + ['match_outcome'])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    y = df['match_outcome'].eq('Relationship Formed').astype(int)
    X = df[FEATURES].copy()
    X['InterestCount'] = X['interest_tags'].fillna('').map(
        lambda s: sum(bool(tag.strip()) for tag in str(s).split(',')))
    X = X.drop(columns=['interest_tags'])
    numeric = X.select_dtypes(include='number').columns.tolist()
    categorical = X.select_dtypes(exclude='number').columns.tolist()
    preprocess = ColumnTransformer([
        ('numeric', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())]), numeric),
        ('categorical', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))]), categorical)
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)
    model = Pipeline([
        ('preprocess', preprocess),
        ('classifier', LogisticRegression(class_weight='balanced',
                                          max_iter=1000, random_state=42))
    ])
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    print(f'Dataset: {len(df):,} records; positive outcomes: {y.sum():,}')
    print(f'Test: {len(y_test):,} records; positives: {y_test.sum():,}')
    for label, value in [
        ('Precision', precision_score(y_test, predictions, zero_division=0)),
        ('Recall', recall_score(y_test, predictions, zero_division=0)),
        ('F1', f1_score(y_test, predictions, zero_division=0)),
        ('ROC-AUC', roc_auc_score(y_test, probabilities)),
        ('PR-AUC', average_precision_score(y_test, probabilities)),
    ]:
        print(f'{label}: {value:.4f}')

if __name__ == '__main__':
    main()
