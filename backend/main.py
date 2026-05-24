from fastapi import FastAPI, BackgroundTasks
from sqlalchemy import create_engine, Column, String, Float, Integer, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import pandas as pd
import numpy as np
import os
import subprocess
import sys
from datetime import datetime
import joblib
from contextlib import contextmanager

# ------------------ Database Setup ------------------
DATABASE_URL = "sqlite:///./electricity.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class ConsumptionRecord(Base):
    __tablename__ = "consumption"
    id = Column(Integer, primary_key=True, index=True)
    household = Column(String)
    timestamp = Column(DateTime)
    consumption_kw = Column(Float)
    is_anomaly_truth = Column(Boolean, default=False)

class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True, index=True)
    household = Column(String)
    anomaly_score = Column(Float)
    motif_explanation = Column(String)
    timestamp = Column(DateTime)

Base.metadata.create_all(bind=engine)

@contextmanager
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ------------------ Helper Functions ------------------
def run_data_generation():
    script_path = os.path.join(os.path.dirname(__file__), "..", "data", "generate_synthetic.py")
    result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Data generation error: {result.stderr}")
        return
    from config.settings import DATA_DIR
    csv_path = os.path.join(DATA_DIR, "consumption.csv")
    if not os.path.exists(csv_path):
        print("CSV not found after generation")
        return
    df = pd.read_csv(csv_path)
    with get_db() as db:
        db.query(ConsumptionRecord).delete()
        for _, row in df.iterrows():
            record = ConsumptionRecord(
                household=row['household'],
                timestamp=pd.to_datetime(row['timestamp']),
                consumption_kw=row['consumption_kw'],
                is_anomaly_truth=bool(row['is_anomaly'])
            )
            db.add(record)
        db.commit()
    print(f"Loaded {len(df)} records into database")

def run_detection_pipeline():
    from ml.load_curves import build_daily_curves
    from ml.motif_features import compute_motif_features
    from ml.anomaly_detector import train_anomaly_detector, predict_anomalies
    from config.settings import MODELS_DIR

    with get_db() as db:
        df = pd.read_sql(db.query(ConsumptionRecord).statement, db.bind)
    if df.empty:
        print("No consumption data found. Generate data first.")
        return

    daily_curves = build_daily_curves(df)
    if not daily_curves:
        print("Could not build daily curves")
        return

    features, dict_learner, max_len = compute_motif_features(daily_curves)
    if features is None:
        print("Motif feature extraction failed")
        return

    clf, X, households = train_anomaly_detector(features)
    scores, labels = predict_anomalies(clf, features, households)

    # Save alerts to database
    with get_db() as db:
        db.query(Alert).delete()
        for hh, score, label in zip(households, scores, labels):
            if label == -1:
                alert = Alert(
                    household=hh,
                    anomaly_score=float(score),
                    motif_explanation=f"Unusual motif pattern (score={score:.2f})",
                    timestamp=datetime.now()
                )
                db.add(alert)
        db.commit()
    print(f"Detection complete. Found {sum(labels==-1)} anomalies. Alerts saved.")

# ------------------ FastAPI App ------------------
app = FastAPI(title="Electricity Pattern Discovery API")

@app.get("/")
def root():
    return {"message": "Backend Working with Real ML"}

@app.post("/api/generate-data")
async def generate_data(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_data_generation)
    return {"message": "Data generation started in background"}

@app.get("/api/consumption")
def get_consumption(limit: int = 100):
    with get_db() as db:
        records = db.query(ConsumptionRecord).order_by(ConsumptionRecord.timestamp.desc()).limit(limit).all()
    return records

@app.post("/api/run-detection")
async def run_detection(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_detection_pipeline)
    return {"message": "Detection started"}

@app.get("/api/alerts")
def get_alerts():
    with get_db() as db:
        alerts = db.query(Alert).order_by(Alert.anomaly_score.desc()).all()
    return alerts

@app.get("/api/metrics")
def get_metrics():
    from config.settings import GROUND_TRUTH_DIR
    gt_path = os.path.join(GROUND_TRUTH_DIR, "all_labels.csv")
    if not os.path.exists(gt_path):
        return {"error": "Ground truth not found. Generate data first."}
    gt_df = pd.read_csv(gt_path)
    with get_db() as db:
        alerts = db.query(Alert).all()
    alerted_households = set(a.household for a in alerts)
    gt_df['predicted'] = gt_df['household'].apply(lambda x: 1 if x in alerted_households else 0)
    y_true = gt_df['is_anomaly'].values
    y_pred = gt_df['predicted'].values
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    return {"precision": round(precision,3), "recall": round(recall,3), "f1": round(f1,3)}