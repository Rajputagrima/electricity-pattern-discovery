import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import DATA_DIR, GROUND_TRUTH_DIR, N_HOUSEHOLDS, N_DAYS, ANOMALY_FRACTION, RANDOM_SEED

np.random.seed(RANDOM_SEED)

def generate_normal_profile(household_id, start_date):
    """Generate a normal daily load curve (24 hours)."""
    # Base shape: morning ramp (7-9), daytime stable, evening peak (18-21), night low
    hour = np.arange(24)
    # typical residential shape
    base = 0.5 + 0.3 * np.sin((hour - 12) * np.pi / 12) ** 2  # symmetric
    morning_peak = 0.4 * np.exp(-((hour - 8) ** 2) / 8)
    evening_peak = 0.8 * np.exp(-((hour - 20) ** 2) / 6)
    shape = base + morning_peak + evening_peak
    # normalize to max ~1.2 kW, then scale by random factor per household
    shape = shape / shape.max()
    scale = np.random.uniform(0.8, 2.5)  # average peak between 0.8 and 2.5 kW
    shape = shape * scale
    # add random noise
    shape += np.random.normal(0, 0.05, 24)
    shape = np.clip(shape, 0, None)
    return shape

def generate_anomaly_profile(anomaly_type):
    """Generate anomalous daily profile."""
    if anomaly_type == "spike":
        # Sudden spike at one hour
        profile = np.random.uniform(0.2, 0.5, 24)
        spike_hour = np.random.randint(8, 22)
        profile[spike_hour] += np.random.uniform(3, 8)
    elif anomaly_type == "flatline":
        # Very low consumption all day (possible meter fault)
        profile = np.random.uniform(0.01, 0.1, 24)
    elif anomaly_type == "midnight_surge":
        profile = np.random.uniform(0.2, 0.6, 24)
        for h in range(22, 24):
            profile[h] += np.random.uniform(1, 3)
        for h in range(0, 4):
            profile[h] += np.random.uniform(1, 2)
    elif anomaly_type == "zero":
        profile = np.zeros(24)
    else:
        # random weird shape
        profile = np.random.exponential(0.5, 24)
    return np.clip(profile, 0, 10)

def main():
    print("Generating synthetic electricity consumption data...")
    households = [f"H_{i:03d}" for i in range(N_HOUSEHOLDS)]
    start_date = datetime(2024, 1, 1)
    
    all_data = []  # list of (household, date, hour, consumption, is_anomaly)
    anomaly_count = 0
    total_days = N_HOUSEHOLDS * N_DAYS
    target_anomalies = int(total_days * ANOMALY_FRACTION)
    
    # Pre-assign anomaly days for reproducibility
    anomaly_indices = set(np.random.choice(total_days, target_anomalies, replace=False))
    idx = 0
    
    for household in households:
        for day_offset in range(N_DAYS):
            current_date = start_date + timedelta(days=day_offset)
            # Determine if this day is anomalous for this household
            is_anomaly = idx in anomaly_indices
            if is_anomaly:
                anomaly_count += 1
                # choose random anomaly type
                anomaly_type = np.random.choice(['spike', 'flatline', 'midnight_surge', 'zero', 'random'])
                profile = generate_anomaly_profile(anomaly_type)
            else:
                profile = generate_normal_profile(household, current_date)
                # add day-of-week effect for normal days (weekend slightly lower)
                if current_date.weekday() >= 5:
                    profile *= 0.8
            for hour, consumption in enumerate(profile):
                timestamp = current_date + timedelta(hours=hour)
                all_data.append([household, timestamp, consumption, is_anomaly])
            idx += 1
    
    df = pd.DataFrame(all_data, columns=['household', 'timestamp', 'consumption_kw', 'is_anomaly'])
    df = df.sort_values(['household', 'timestamp']).reset_index(drop=True)
    
    # Save raw consumption (without ground truth? We'll save separately)
    tx_path = os.path.join(DATA_DIR, "consumption.csv")
    df.to_csv(tx_path, index=False)
    print(f"Saved {len(df)} records to {tx_path}")
    
    # Save ground truth: for each household, list anomalous dates
    ground_truth = df[df['is_anomaly'] == True][['household', 'timestamp']].copy()
    ground_truth['date'] = ground_truth['timestamp'].dt.date
    ground_truth = ground_truth.groupby(['household', 'date']).size().reset_index(name='count')
    ground_truth['is_anomaly'] = 1
    gt_path = os.path.join(GROUND_TRUTH_DIR, "anomaly_days.csv")
    ground_truth.to_csv(gt_path, index=False)
    print(f"Ground truth saved to {gt_path}")
    
    # Also save a summary for evaluation
    summary = df.groupby(['household', df['timestamp'].dt.date])['is_anomaly'].max().reset_index()
    summary.columns = ['household', 'date', 'is_anomaly']
    summary.to_csv(os.path.join(GROUND_TRUTH_DIR, "all_labels.csv"), index=False)
    
    print(f"Total days: {total_days}, Anomaly days: {anomaly_count} ({anomaly_count/total_days:.1%})")
    print("Done.")

if __name__ == "__main__":
    main()