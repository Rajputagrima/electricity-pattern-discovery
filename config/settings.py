import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
GROUND_TRUTH_DIR = os.path.join(BASE_DIR, "data", "ground_truth")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(GROUND_TRUTH_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

RANDOM_SEED = 42
N_HOUSEHOLDS = 100
N_DAYS = 90
POINTS_PER_DAY = 24
ANOMALY_FRACTION = 0.10

MOTIF_DICT_SIZE = 15
SPARSITY_ALPHA = 0.1
ISOLATION_FOREST_CONTAMINATION = 0.10
CHANGE_POINT_MIN_LEN = 4

# Database URL for SQLite
DATABASE_URL = "sqlite:///./electricity.db"