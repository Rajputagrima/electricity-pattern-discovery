from fastapi import APIRouter, BackgroundTasks
from backend.database import SessionLocal, ConsumptionRecord
import pandas as pd
import os
import subprocess
import sys

router = APIRouter()

def run_data_generation():
    script_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "generate_synthetic.py")
    result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Data generation error: {result.stderr}")
        return
    # Load generated data into DB
    from config.settings import DATA_DIR
    csv_path = os.path.join(DATA_DIR, "consumption.csv")
    if not os.path.exists(csv_path):
        print("CSV not found after generation")
        return
    df = pd.read_csv(csv_path)
    db = SessionLocal()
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
    db.close()
    print(f"Loaded {len(df)} records into database")

@router.post("/generate-data")
async def generate_data(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_data_generation)
    return {"message": "Data generation started in background"}

@router.get("/consumption")
def get_consumption(limit: int = 100):
    db = SessionLocal()
    records = db.query(ConsumptionRecord).order_by(ConsumptionRecord.timestamp.desc()).limit(limit).all()
    db.close()
    return records