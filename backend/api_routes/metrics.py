from fastapi import APIRouter
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
import os
from backend.database import SessionLocal, Alert
from config.settings import GROUND_TRUTH_DIR

router = APIRouter()

@router.get("/metrics")
def get_metrics():
    gt_path = os.path.join(GROUND_TRUTH_DIR, "all_labels.csv")
    if not os.path.exists(gt_path):
        return {"error": "Ground truth not found. Generate data first."}
    gt_df = pd.read_csv(gt_path)
    db = SessionLocal()
    alerts = db.query(Alert).all()
    db.close()
    alerted_households = set(a.household for a in alerts)
    gt_df['predicted'] = gt_df['household'].apply(lambda x: 1 if x in alerted_households else 0)
    y_true = gt_df['is_anomaly'].values
    y_pred = gt_df['predicted'].values
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    return {"precision": round(precision,3), "recall": round(recall,3), "f1": round(f1,3)}