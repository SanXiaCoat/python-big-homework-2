"""Project paths and hyperparameters."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
ANNOTATION_DIR = DATASET_DIR
IMAGE_DIR = DATASET_DIR / "Charlotte-ThermalFace"
OUTPUT_DIR = ROOT / "outputs"

IMAGE_SIZE = (224, 224)
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
NUM_WORKERS = 0

# Sensation: -1 cold, 0 neutral, 1 warm, 2 hot
# Binary: abnormal (fever-like warmth) when sensation >= 1
ABNORMAL_SENSATION_THRESHOLD = 1

# Pose split: Charlotte uses ~72 landmarks (frontal) vs ~43 (profile)
# frontal if landmark_count >= FRONTAL_MIN_LANDMARKS else profile
FRONTAL_MIN_LANDMARKS = 60

# Label source: "sensation" (subjective) or "estimated_temp" (env-corrected radiometric)
LABEL_MODE = "estimated_temp"
TEMP_CALIBRATION_PATH = OUTPUT_DIR / "temp_calibration.json"
