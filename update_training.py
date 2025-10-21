"""
Script to retrain malware detection models with enhanced ensemble and
unsupervised integration. This script performs the following steps:

1. Load the malware dataset and engineer domain‑informed features.
2. Compute anomaly flags using Isolation Forest, K‑Means and One‑Class SVM.
3. Assemble a preprocessing pipeline with a ColumnTransformer that
   includes placeholder categorical handling.
4. Train multiple supervised classifiers (Logistic Regression, Random
   Forest, Support Vector Machine, Histogram Gradient Boosting) as well
   as ensemble methods (VotingClassifier, StackingClassifier).
5. Evaluate models on a stratified test set with metrics: accuracy,
   precision, recall, F1 and AUC. Confusion matrices are stored for
   later analysis.
6. Perform McNemar's tests between selected models to assess
   significance of performance differences.
7. Measure inference latency across repeated batches to assess
   production readiness.
8. Conduct a simple adversarial perturbation experiment to probe
   robustness of the best model.
9. Save the best performing model, preprocessing pipeline and
   comprehensive metadata to the `models/` directory.

Run this script from the project root:

    python update_training.py
"""

from __future__ import annotations

import os
import json
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from statsmodels.stats.contingency_tables import mcnemar


def compute_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer domain‑informed numeric features."""
    df = df.copy()
    df['Entropy_Range'] = df['SectionMaxEntropy'] - df['SectionMinEntropy']
    df['Rawsize_Ratio'] = (df['SectionMaxRawsize'] + 1) / (df['SectionMinRawsize'] + 1)
    df['Virtualsize_Ratio'] = (df['SectionMaxVirtualsize'] + 1) / (df['SectionMinVirtualsize'] + 1)
    df['Physical_Virtual_Ratio'] = (df['SectionMaxPhysical'] + 1) / (df['SectionMaxVirtual'] + 1)
    df['SuspiciousImport_Bool'] = (df['SuspiciousImportFunctions'] > 0).astype(int)
    df['SuspiciousName_Bool'] = (df['SuspiciousNameSection'] > 0).astype(int)
    return df


def compute_anomaly_flags(X: pd.DataFrame) -> pd.DataFrame:
    """Compute anomaly flags using unsupervised methods.

    IsolationForest predicts -1 for anomalies; we map to 1.
    K‑Means anomalies are defined using distance percentile threshold.
    One‑Class SVM predicts -1 for anomalies; map to 1.
    Returns a DataFrame with boolean flags.
    """
    X_numeric = X.select_dtypes(include=np.number)
    # Isolation Forest
    iso = IsolationForest(contamination=0.1, n_estimators=100, random_state=42)
    iso_pred = iso.fit_predict(X_numeric)
    iso_flag = (iso_pred == -1).astype(int)
    # KMeans
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_numeric)
    from sklearn.metrics import pairwise_distances
    distances = pairwise_distances(X_numeric, kmeans.cluster_centers_)
    dists = distances[np.arange(len(X_numeric)), cluster_labels]
    threshold = np.percentile(dists, 90)
    kmeans_flag = (dists > threshold).astype(int)
    # One‑Class SVM
    ocsvm = OneClassSVM(kernel='rbf', nu=0.1, gamma='scale', cache_size=200, max_iter=200)
    oc_pred = ocsvm.fit_predict(X_numeric)
    oc_flag = (oc_pred == -1).astype(int)
    return pd.DataFrame({
        'IsoForest_Anom': iso_flag,
        'KMeans_Anom': kmeans_flag,
        'OCSVM_Anom': oc_flag
    }, index=X.index)


def main():
    # Paths
    project_root = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_root, 'dataset_malwares.csv')
    model_dir = os.path.join(project_root, 'models')
    os.makedirs(model_dir, exist_ok=True)

    # Load dataset
    df = pd.read_csv(data_path)
    if 'Name' in df.columns:
        df = df.drop(columns=['Name'])
    # Engineer domain features
    df = compute_domain_features(df)
    # Compute anomaly flags
    anomaly_flags = compute_anomaly_flags(df.drop(columns=['Malware']))
    df = pd.concat([df, anomaly_flags], axis=1)
    # Add consensus anomaly flag (>=2 methods)
    df['Anomaly_Consensus'] = (anomaly_flags.sum(axis=1) >= 2).astype(int)

    # Define features and target
    y = df['Malware']
    X = df.drop(columns=['Malware'])

    # Identify numeric and categorical columns
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    num_cols = X.select_dtypes(include=np.number).columns.tolist()

    # Preprocessing pipeline with placeholders for categorical features
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, num_cols),
        ('cat', categorical_pipeline, cat_cols)
    ], remainder='passthrough')

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

    # Define base estimators
    estimators = {
        'LogisticRegression': LogisticRegression(max_iter=1000, class_weight='balanced'),
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight='balanced'),
        'SVM_RBF': SVC(kernel='rbf', probability=True, class_weight='balanced'),
        'HistGradientBoosting': HistGradientBoostingClassifier(random_state=42)
    }

    # Train base models
    results = {}
    predictions = {}
    for name, clf in estimators.items():
        model = Pipeline([
            ('preprocessor', preprocessor),
            ('clf', clf)
        ])
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        # Compute probabilities or decision scores
        try:
            y_scores = model.predict_proba(X_test)[:, 1]
        except Exception:
            try:
                y_scores = model.decision_function(X_test)
            except Exception:
                y_scores = y_pred
        results[name] = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'auc': roc_auc_score(y_test, y_scores),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        predictions[name] = y_pred

    # Train VotingClassifier (soft voting)
    voting_clf = VotingClassifier(
        estimators=[('lr', estimators['LogisticRegression']),
                   ('rf', estimators['RandomForest']),
                   ('hgb', estimators['HistGradientBoosting'])],
        voting='soft'
    )
    voting_model = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', voting_clf)
    ])
    voting_model.fit(X_train, y_train)
    y_pred_voting = voting_model.predict(X_test)
    y_scores_voting = voting_model.predict_proba(X_test)[:, 1]
    results['VotingClassifier'] = {
        'model': voting_model,
        'accuracy': accuracy_score(y_test, y_pred_voting),
        'precision': precision_score(y_test, y_pred_voting),
        'recall': recall_score(y_test, y_pred_voting),
        'f1': f1_score(y_test, y_pred_voting),
        'auc': roc_auc_score(y_test, y_scores_voting),
        'confusion_matrix': confusion_matrix(y_test, y_pred_voting)
    }
    predictions['VotingClassifier'] = y_pred_voting

    # Train StackingClassifier
    stacking_clf = StackingClassifier(
        estimators=[('lr', estimators['LogisticRegression']),
                   ('rf', estimators['RandomForest']),
                   ('hgb', estimators['HistGradientBoosting'])],
        final_estimator=LogisticRegression(max_iter=500, class_weight='balanced'),
        passthrough=False
    )
    stacking_model = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', stacking_clf)
    ])
    stacking_model.fit(X_train, y_train)
    y_pred_stack = stacking_model.predict(X_test)
    y_scores_stack = stacking_model.predict_proba(X_test)[:, 1]
    results['StackingClassifier'] = {
        'model': stacking_model,
        'accuracy': accuracy_score(y_test, y_pred_stack),
        'precision': precision_score(y_test, y_pred_stack),
        'recall': recall_score(y_test, y_pred_stack),
        'f1': f1_score(y_test, y_pred_stack),
        'auc': roc_auc_score(y_test, y_scores_stack),
        'confusion_matrix': confusion_matrix(y_test, y_pred_stack)
    }
    predictions['StackingClassifier'] = y_pred_stack

    # Hybrid model: classify as malware if best supervised OR consensus anomaly
    # Use best performing supervised model by F1
    best_supervised_name = max([k for k in results if k not in ['VotingClassifier','StackingClassifier']], key=lambda k: results[k]['f1'])
    best_supervised_model = results[best_supervised_name]['model']
    # Create test dataset with anomaly consensus
    anomaly_test = compute_anomaly_flags(X_test.drop(columns=cat_cols))
    consensus = (anomaly_test.sum(axis=1) >= 2).astype(int).values
    supervised_preds = best_supervised_model.predict(X_test)
    hybrid_preds = np.where((supervised_preds == 1) | (consensus == 1), 1, 0)
    results['HybridConsensus'] = {
        'model': None,
        'accuracy': accuracy_score(y_test, hybrid_preds),
        'precision': precision_score(y_test, hybrid_preds),
        'recall': recall_score(y_test, hybrid_preds),
        'f1': f1_score(y_test, hybrid_preds),
        'auc': roc_auc_score(y_test, hybrid_preds),
        'confusion_matrix': confusion_matrix(y_test, hybrid_preds)
    }
    predictions['HybridConsensus'] = hybrid_preds

    # Perform McNemar tests comparing best two supervised models
    # Identify top two models by F1
    sorted_models = sorted(results.items(), key=lambda x: x[1]['f1'], reverse=True)
    m1, m2 = sorted_models[0][0], sorted_models[1][0]
    m1_preds = predictions[m1]
    m2_preds = predictions[m2]
    # Build contingency table for McNemar: [[both_correct, m1_correct_m2_wrong], [m2_correct_m1_wrong, both_wrong]]
    both_correct = np.sum((m1_preds == y_test) & (m2_preds == y_test))
    m1_only = np.sum((m1_preds == y_test) & (m2_preds != y_test))
    m2_only = np.sum((m2_preds == y_test) & (m1_preds != y_test))
    both_wrong = np.sum((m1_preds != y_test) & (m2_preds != y_test))
    table = [[both_correct, m1_only],[m2_only, both_wrong]]
    mcnemar_result = mcnemar(table, exact=False)

    # Latency measurement on best model
    best_model_name = sorted_models[0][0]
    best_model = results[best_model_name]['model']
    # Generate random batches from test set
    batch_size = 256
    runs = 10
    latencies = []
    X_test_prepared = X_test.copy()
    for _ in range(runs):
        idx = np.random.choice(len(X_test_prepared), batch_size, replace=False)
        X_batch = X_test_prepared.iloc[idx]
        start = time.time()
        _ = best_model.predict(X_batch)
        latencies.append(time.time() - start)
    latency_median = float(np.median(latencies))
    latency_p95 = float(np.percentile(latencies, 95))

    # Adversarial perturbation: add noise to top 5 features of RF importances and measure drop in recall
    # Fit a RF on training set to get feature importances
    rf_full = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight='balanced')
    rf_full.fit(X_train, y_train)
    importances = rf_full.feature_importances_
    top_indices = np.argsort(importances)[-5:][::-1]
    top_features = X_train.columns[top_indices]
    # Perturb 10% of malware samples in the test set
    malware_mask = y_test == 1
    malware_X = X_test[malware_mask].copy()
    perturb_idx = np.random.choice(malware_X.index, size=int(0.1*len(malware_X)), replace=False)
    perturbed = malware_X.loc[perturb_idx].copy()
    for feat in top_features:
        std = X_train[feat].std()
        noise = np.random.normal(0, 0.1*std, size=len(perturbed))
        perturbed[feat] = perturbed[feat] + noise
    # Replace original rows with perturbed ones
    X_test_adv = X_test.copy()
    X_test_adv.loc[perturb_idx, top_features] = perturbed[top_features]
    adv_preds = best_model.predict(X_test_adv)
    adv_recall = recall_score(y_test, adv_preds)
    normal_recall = results[best_model_name]['recall']

    # Save best model and preprocessing for deployment
    # Fit best model on full data
    best_model.fit(X, y)
    import joblib
    joblib.dump(best_model, os.path.join(model_dir, 'best_model.pkl'))
    # Extract preprocessor
    joblib.dump(preprocessor, os.path.join(model_dir, 'preprocessing_pipeline.pkl'))

    # Prepare metadata
    metadata = {
        'best_model': best_model_name,
        'metrics': {name: {k: float(v[k]) if k != 'confusion_matrix' and k != 'model' else None for k in v} for name, v in results.items()},
        'confusion_matrices': {name: results[name]['confusion_matrix'].tolist() for name in results},
        'feature_names': list(X.columns),
        'feature_importances': [{'feature': feat, 'importance': float(importances[idx])} for feat, idx in zip(top_features, top_indices)],
        'mcnemar': {'models': [m1, m2], 'statistic': mcnemar_result.statistic, 'p_value': mcnemar_result.pvalue},
        'latency': {'median_seconds': latency_median, 'p95_seconds': latency_p95},
        'adversarial': {'normal_recall': float(normal_recall), 'adv_recall': float(adv_recall)}
    }
    with open(os.path.join(model_dir, 'model_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    print('Training complete. Best model:', best_model_name)


if __name__ == '__main__':
    main()