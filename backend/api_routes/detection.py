from fastapi import APIRouter, BackgroundTasks
from backend.database import SessionLocal, ConsumptionRecord, Alert
import pandas as pd
from backend.tasks import run_detection_pipeline

router = APIRouter()

def run_detection_task():
    db = SessionLocal()
    df = pd.read_sql(db.query(ConsumptionRecord).statement, db.bind)
    db.close()
    if df.empty:
        print("No data to run detection")
        return
    run_detection_pipeline(df)

@router.post("/run-detection")
async def run_detection(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_detection_task)
    return {"message": "Detection started"}

@router.get("/alerts")
def get_alerts():
    db = SessionLocal()
    alerts = db.query(Alert).order_by(Alert.anomaly_score.desc()).all()
    db.close()
    return alerts