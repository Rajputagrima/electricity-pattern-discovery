import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
import os
from config.settings import MODELS_DIR, ISOLATION_FOREST_CONTAMINATION

def train_anomaly_detector(household_features):
    households = list(household_features.keys())
    feature_matrix = []
    for hh in households:
        f = household_features[hh]
        row = np.concatenate([f['motif_freq'], [f['entropy'], f['recon_error']]])
        feature_matrix.append(row)
    X = np.array(feature_matrix)
    clf = IsolationForest(contamination=ISOLATION_FOREST_CONTAMINATION, random_state=42)
    clf.fit(X)
    joblib.dump(clf, os.path.join(MODELS_DIR, 'isolation_forest.pkl'))
    np.save(os.path.join(MODELS_DIR, 'households.npy'), np.array(households))
    return clf, X, households

def predict_anomalies(clf, household_features, households):
    feature_matrix = []
    for hh in households:
        f = household_features[hh]
        row = np.concatenate([f['motif_freq'], [f['entropy'], f['recon_error']]])
        feature_matrix.append(row)
    X = np.array(feature_matrix)
    scores = clf.decision_function(X)
    labels = clf.predict(X)
    return scores, labels