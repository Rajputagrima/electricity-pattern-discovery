import pandas as pd
import numpy as np
from sqlalchemy.orm import Session
from backend.database import SessionLocal, Alert
from ml.load_curves import build_daily_curves
from ml.motif_features import compute_motif_features
from ml.anomaly_detector import train_anomaly_detector, predict_anomalies
from config.settings import MODELS_DIR
import joblib
import os
import pickle
from datetime import datetime

def run_detection_pipeline(consumption_df):
    # Build daily curves
    daily_curves = build_daily_curves(consumption_df)
    if not daily_curves:
        print("No daily curves built")
        return
    
    # Check if models exist
    model_path = os.path.join(MODELS_DIR, 'isolation_forest.pkl')
    dict_path = os.path.join(MODELS_DIR, 'dictionary.pkl')
    
    if os.path.exists(dict_path) and os.path.exists(model_path):
        with open(dict_path, 'rb') as f:
            dict_learner = pickle.load(f)
        # Need to load max_len? We'll recompute for simplicity
        household_features, dict_learner, max_len = compute_motif_features(daily_curves)
        clf = joblib.load(model_path)
        households = list(household_features.keys())
        scores, labels = predict_anomalies(clf, household_features, households)
    else:
        household_features, dict_learner, max_len = compute_motif_features(daily_curves)
        if household_features is None:
            print("No features computed")
            return
        clf, _, households = train_anomaly_detector(household_features)
        scores, labels = predict_anomalies(clf, household_features, households)
        # Save dictionary
        with open(dict_path, 'wb') as f:
            pickle.dump(dict_learner, f)
    
    # Store alerts
    db = SessionLocal()
    db.query(Alert).delete()
    for hh, score, label in zip(households, scores, labels):
        if label == -1:
            explanation = f"Unusual motif pattern (score={score:.2f})"
            alert = Alert(
                household=hh,
                anomaly_score=float(score),
                motif_explanation=explanation,
                timestamp=datetime.now()
            )
            db.add(alert)
    db.commit()
    db.close()
    print(f"Detection complete. Found {sum(1 for l in labels if l==-1)} anomalies.")