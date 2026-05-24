import os
import requests

# The frontend will automatically find the correct backend URL.
# If you run it on your own computer, it connects to the local backend.
# If you run it on the internet, it uses the online address you provide.
API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8001/api")

def generate_data():
    try:
        response = requests.post(f"{API_BASE}/generate-data")
        return response
    except Exception:
        return None

def run_detection():
    try:
        response = requests.post(f"{API_BASE}/run-detection")
        return response
    except Exception:
        return None

def get_alerts():
    try:
        response = requests.get(f"{API_BASE}/alerts")
        return response.json() if response.status_code == 200 else []
    except Exception:
        return []

def get_metrics():
    try:
        response = requests.get(f"{API_BASE}/metrics")
        return response.json() if response.status_code == 200 else {"error": "Could not fetch"}
    except Exception:
        return {"error": "Connection failed"}