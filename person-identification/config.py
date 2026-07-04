import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# InsightFace
MODEL_NAME = "buffalo_l"

# Clustering
DBSCAN_EPS = 0.45
DBSCAN_MIN_SAMPLES = 2

# Similarity
SIMILARITY_THRESHOLD = 0.65

# Output
CSV_FILE = "results.csv"